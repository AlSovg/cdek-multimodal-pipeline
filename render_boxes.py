import blenderproc as bproc  # должен быть первой строкой (требование blenderproc run)
# 3D-сцены посылок в BlenderProc: коробка + этикетка из gen_labels.py + повреждения по классам/степеням.
#
# blenderproc run render_boxes.py --labels data/labels --out data/render --n 50
# Размеры коробки берутся из gt этикетки (dimensions_cm), поэтому поля этикетки и геометрия согласованы.
# На сцену: NNNNNN_overview.png/.json (T2/T3) и NNNNNN_label.png/.json (крупный план этикетки, T1).
# Единицы внутри скрипта — сантиметры, в Blender — метры.

import argparse
import json
import math
import random
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
CLASSES = [("intact", "целая"), ("dent", "вмятина"), ("tear", "разрыв"), ("wet", "намокание"), ("opened", "вскрытие")]
SEVERITY_RU = {0: "нет", 1: "незначительное", 2: "умеренное", 3: "сильное"}
BOX_COLORS = [("коричневый", (150, 108, 68), .45), ("светло-коричневый", (186, 146, 100), .25),
              ("тёмно-коричневый", (108, 74, 44), .15), ("белый", (226, 223, 214), .15)]
TAPES = [("прозрачный", (225, 195, 140)), ("коричневый", (160, 110, 55)), ("белый", (236, 236, 230))]
FACE_RU = {"front": "передняя грань", "right": "боковая грань", "top": "верхняя грань (клапаны)",
           "back": "задняя грань", "left": "левая грань", "bottom": "дно"}
FONT = "C:/Windows/Fonts/arialbd.ttf"
TAPE_W = 4.8  # см


# ---------- геометрия ----------

def faces_def(L, W, H):
    """face -> (origin, axis_u, axis_v, size_u, size_v); axis_u x axis_v = внешняя нормаль. Центр коробки в 0."""
    l, w, h = L / 2, W / 2, H / 2
    return {
        "front": ((-l, -w, -h), (1, 0, 0), (0, 0, 1), L, H),
        "back": ((l, w, -h), (-1, 0, 0), (0, 0, 1), L, H),
        "right": ((l, -w, -h), (0, 1, 0), (0, 0, 1), W, H),
        "left": ((-l, w, -h), (0, -1, 0), (0, 0, 1), W, H),
        "top": ((-l, -w, h), (1, 0, 0), (0, 1, 0), L, W),
        "bottom": ((-l, w, -h), (1, 0, 0), (0, -1, 0), L, W),
    }


def fpoint(fd, u, v):
    o, au, av = (np.array(x, float) for x in fd[:3])
    return o + np.multiply.outer(u, au) + np.multiply.outer(v, av)


def fnormal(fd):
    return np.cross(fd[1], fd[2]).astype(float)


def grid(fd, u0, u1, v0, v1, step):
    nu, nv = max(2, math.ceil((u1 - u0) / step)), max(2, math.ceil((v1 - v0) / step))
    U, V = np.meshgrid(np.linspace(u0, u1, nu + 1), np.linspace(v0, v1, nv + 1))
    U, V = U.ravel(), V.ravel()
    idx = lambda i, j: j * (nu + 1) + i
    quads = [(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)) for j in range(nv) for i in range(nu)]
    return fpoint(fd, U, V), U, V, np.array(quads)


class Displace:
    """Список вмятин: P' = P - dir * depth * falloff(|P-c|/r) * (1 + шум). Аналог displace-модификатора."""

    def __init__(self, seed):
        rs = np.random.RandomState(seed)
        self.k = rs.normal(size=(8, 3)) * rs.uniform(0.3, 1.2, (8, 1))
        self.ph = rs.uniform(0, 2 * np.pi, 8)
        self.ops = []

    def noise(self, P):
        return np.sin(P @ self.k.T + self.ph).sum(1) / np.sqrt(8)

    def add(self, c, d, r, depth, rough=0.25):
        self.ops.append((np.asarray(c, float), np.asarray(d, float) / np.linalg.norm(d), r, depth, rough))

    def __call__(self, P):
        P = P.copy()
        for c, d, r, depth, rough in self.ops:
            t = np.linalg.norm(P - c, axis=1) / r
            f = np.clip(1 - t ** 2, 0, 1) ** 2
            P -= np.outer(depth * f * (1 + rough * self.noise(P)), d)
        return P


def open_flap(P, side, angle, w, h):
    """side=-1: клапан у передней кромки (петля y=-w), +1: у задней (y=+w)."""
    q = P - np.array([0, side * w, h])
    a = -side * math.radians(angle)
    y = q[:, 1] * math.cos(a) - q[:, 2] * math.sin(a)
    z = q[:, 1] * math.sin(a) + q[:, 2] * math.cos(a)
    return np.stack([P[:, 0], y + side * w, z + h], 1)


# ---------- текстура коробки (атлас граней) ----------

class Atlas:
    def __init__(self, L, W, H, base_rgb, nrng):
        self.L, self.W, self.H = L, W, H
        g = 1.0
        self.ppc = min(12.0, 4096 / (L + W + g), 4096 / (2 * W + 2 * H + 3 * g))
        self.rect = {"top": (0, 0), "bottom": (0, W + g), "front": (0, 2 * W + 2 * g),
                     "back": (0, 2 * W + H + 3 * g), "right": (L + g, 0), "left": (L + g, H + g)}
        self.size_cm = (L + W + g, max(2 * W + 2 * H + 3 * g, 2 * H + g))
        self.fd = faces_def(L, W, H)
        self.col, self.alpha, self.rough = {}, {}, {}
        for f, d in self.fd.items():
            pw, ph = int(round(d[3] * self.ppc)), int(round(d[4] * self.ppc))
            self.col[f] = cardboard(pw, ph, base_rgb, self.ppc, nrng)
            self.alpha[f] = Image.new("L", (pw, ph), 255)
            self.rough[f] = Image.new("L", (pw, ph), 220)

    def px(self, f, u, v):
        return (u * self.ppc, (self.fd[f][4] - v) * self.ppc)

    def uv(self, f, U, V):
        x0, y0 = self.rect[f]
        sw, sh = self.size_cm
        return np.stack([(x0 + U) / sw, 1 - (y0 + self.fd[f][4] - V) / sh], 1)

    def poly(self, f, pts):
        return [self.px(f, u, v) for u, v in pts]

    def save(self, path_col, path_rough):
        sw, sh = (int(math.ceil(s * self.ppc)) for s in self.size_cm)
        col = Image.new("RGBA", (sw, sh), (0, 0, 0, 255))
        rough = Image.new("L", (sw, sh), 220)
        for f in self.fd:
            x0, y0 = (int(round(c * self.ppc)) for c in self.rect[f])
            c = self.col[f].copy()
            c.putalpha(self.alpha[f])
            col.paste(c, (x0, y0))
            rough.paste(self.rough[f], (x0, y0))
        col.save(path_col)
        rough.save(path_rough)


def lowfreq(nrng, w, h, cells):
    g = nrng.standard_normal((cells, max(2, cells * w // max(h, 1)))).astype(np.float32)
    return np.asarray(Image.fromarray(g).resize((w, h), Image.BICUBIC))


def cardboard(w, h, rgb, ppc, nrng):
    a = np.ones((h, w, 1), np.float32) * np.array(rgb, np.float32)
    shade = 1 + 0.05 * lowfreq(nrng, w, h, 4) + 0.025 * nrng.standard_normal((h, w))
    yy = np.arange(h)[:, None] / ppc
    shade += 0.012 * np.sin(yy * 2 * np.pi / 0.8)  # проступающие волны гофры
    a = a * shade[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def blend_poly(atlas, f, pts, rgb, opacity, rough=None):
    img = atlas.col[f]
    layer = Image.new("RGB", img.size, rgb)
    m = Image.new("L", img.size, 0)
    ImageDraw.Draw(m).polygon(atlas.poly(f, pts), fill=int(255 * opacity))
    atlas.col[f] = Image.composite(layer, img, m)
    if rough is not None:
        ImageDraw.Draw(atlas.rough[f]).polygon(atlas.poly(f, pts), fill=rough)


def rect(u0, v0, u1, v1):
    return [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]


def ragged(cx, cy, R, rng, n=28, aspect=1.0, ang=0.0, jag=0.35):
    pts = []
    for k in range(n):
        t = 2 * math.pi * k / n
        r = R * (1 + jag * (rng.random() - 0.5) * 2)
        x, y = r * math.cos(t) * aspect, r * math.sin(t)
        pts.append((cx + x * math.cos(ang) - y * math.sin(ang), cy + x * math.sin(ang) + y * math.cos(ang)))
    return pts


def draw_tape(atlas, name, rgb, rng, top_only=False, skip=None, offset=0.0, angle=0.0, width=TAPE_W):
    """Скотч вдоль шва верхней грани + заход на боковые торцы (left/right)."""
    L, W, H = atlas.L, atlas.W, atlas.H
    op, rough = (0.28, 60) if name == "прозрачный" else (0.9, 90)
    c, hw = W / 2 + offset, width / 2
    dv = math.tan(math.radians(angle)) * L / 2
    blend_poly(atlas, "top", [(0, c - hw - dv), (L, c - hw + dv), (L, c + hw + dv), (0, c + hw - dv)], rgb, op, rough)
    if not top_only:
        ext = min(H * 0.6, rng.uniform(5, 9))
        for f in ("left", "right"):
            if f != skip:
                blend_poly(atlas, f, rect(W / 2 - hw + offset * (1 if f == "right" else -1), H - ext,
                                          W / 2 + hw + offset * (1 if f == "right" else -1), H), rgb, op, rough)


def seam(atlas, gap=0.12):
    L, W = atlas.L, atlas.W
    blend_poly(atlas, "top", rect(0, W / 2 - gap, L, W / 2 + gap), (40, 28, 18), 0.8)


def markings(atlas, rng):
    out = []
    for k, (text, rgb) in enumerate((("ХРУПКОЕ", (190, 30, 30)), ("↑ ВЕРХ ↑", (30, 30, 30)))):
        if rng.random() < 0.25:
            f = rng.choice(["front", "right"])
            d = atlas.fd[f]
            size = int(min(d[3], d[4]) * 0.12 * atlas.ppc)
            if size < 12:
                continue
            dr = ImageDraw.Draw(atlas.col[f])
            x, y = atlas.px(f, rng.uniform(0.05, 0.4) * d[3], rng.uniform(0.2, 0.3) * d[4] + 0.35 * k * d[4])  # разные полосы — не перекрываются
            dr.text((x, y), text, font=ImageFont.truetype(FONT, size), fill=rgb)
            out.append(text)
    return out


# ---------- повреждения ----------

VIS_CORNERS = [((1, -1, 1), "верхний угол"), ((1, -1, -1), "нижний угол"), ((-1, -1, 1), "верхний угол"),
               ((1, 1, 1), "верхний угол")]
VIS_EDGES = [("x", (0, -1, 1), "верхнее ребро"), ("y", (1, 0, 1), "верхнее ребро"),
             ("z", (1, -1, 0), "вертикальное ребро"), ("x", (0, -1, -1), "нижнее ребро")]


def apply_dent(atlas, disp, sev, rng, L, W, H):
    l, w, h = L / 2, W / 2, H / 2
    kind = rng.choices(["corner", "edge", "face"], [0.45, 0.35, 0.2])[0]
    if kind == "corner":
        s, loc = rng.choice(VIS_CORNERS)
        c = np.array([s[0] * l, s[1] * w, s[2] * h])
        d = np.array(s, float)
    elif kind == "edge":
        ax, s, loc = rng.choice(VIS_EDGES)
        t = rng.uniform(-0.3, 0.3)
        c = np.array([s[0] * l, s[1] * w, s[2] * h])
        c["xyz".index(ax)] = t * (L, W, H)["xyz".index(ax)]
        d = np.array(s, float)
    else:
        f = rng.choice(["front", "right", "top"])
        fd = atlas.fd[f]
        c = fpoint(fd, rng.uniform(0.3, 0.7) * fd[3], rng.uniform(0.3, 0.7) * fd[4])
        d, loc = fnormal(fd), f"центр грани ({FACE_RU[f]})"
    m = min(L, W, H)
    r = rng.uniform(*[(3, 5), (6, 9), (10, 15)][sev - 1])
    depth = min(rng.uniform(*[(0.6, 1.2), (1.5, 3.0), (3.5, 6.0)][sev - 1]), 0.35 * m)
    disp.add(c, d, r, depth, rough=[0.25, 0.4, 0.6][sev - 1])
    if sev >= 2:  # потёртости картона в зоне удара
        for f, fd in atlas.fd.items():
            u, v = (c - fd[0]) @ np.array(fd[1]), (c - fd[0]) @ np.array(fd[2])
            if abs((c - fd[0]) @ fnormal(fd)) < r * 0.3 and -r < u < fd[3] + r and -r < v < fd[4] + r:
                for _ in range(3 * sev):
                    pu, pv = u + rng.gauss(0, r / 3), v + rng.gauss(0, r / 3)
                    blend_poly(atlas, f, ragged(pu, pv, rng.uniform(0.3, 1.0), rng, 10, rng.uniform(1, 3),
                                                rng.uniform(0, 3.14)), (215, 190, 155), 0.5)
    return {"kind": kind, "location_ru": loc, "center_cm": c.round(2).tolist(), "radius_cm": round(r, 2),
            "depth_cm": round(depth, 2)}


def apply_tear(atlas, disp, sev, rng, avoid):
    f = rng.choice(["front", "right"] + (["top"] if avoid.get("top_ok", True) else []))
    fd = atlas.fd[f]
    m = min(fd[3], fd[4])
    R = min([rng.uniform(1.5, 2.5), rng.uniform(2.5, 4.5), rng.uniform(6, 10)][sev - 1], 0.3 * m)
    aspect = [rng.uniform(3, 5), rng.uniform(1.2, 2.2), rng.uniform(1.0, 1.8)][sev - 1]
    for _ in range(30):  # не накладываем на этикетку
        u, v = rng.uniform(R * aspect * 0.8, fd[3] - R * aspect * 0.8), rng.uniform(R * 1.2, fd[4] - R * 1.2)
        lab = avoid.get(f)
        if not lab or not (lab[0] - R * aspect < u < lab[2] + R * aspect and lab[1] - R * aspect < v < lab[3] + R * aspect):
            break
    ang = rng.uniform(0, math.pi)
    rw = R * (0.25 if sev == 1 else 1.0)
    hole = ragged(u, v, rw, rng, 32, aspect * (4 if sev == 1 else 1), ang, 0.4)
    ring = ragged(u, v, rw * 1.35 + 0.4, rng, 32, aspect * (4 if sev == 1 else 1) * 0.95, ang, 0.45)
    blend_poly(atlas, f, ring, (196, 172, 132), 0.9)
    # проступившая гофра в рваной кромке
    img = atlas.col[f]
    stripes = Image.new("RGB", img.size, (200, 175, 135))
    dr = ImageDraw.Draw(stripes)
    step = max(2, int(0.35 * atlas.ppc))
    for y in range(0, img.size[1], step):
        dr.line([(0, y), (img.size[0], y)], fill=(165, 135, 95), width=max(1, step // 3))
    m_ = Image.new("L", img.size, 0)
    ImageDraw.Draw(m_).polygon(atlas.poly(f, ragged(u, v, rw * 1.15 + 0.2, rng, 32,
                                                    aspect * (4 if sev == 1 else 1), ang, 0.4)), fill=230)
    atlas.col[f] = Image.composite(stripes, img, m_)
    ImageDraw.Draw(atlas.alpha[f]).polygon(atlas.poly(f, hole), fill=0)
    c = fpoint(fd, u, v)
    if sev >= 2:  # края разрыва вдавлены внутрь
        disp.add(c, fnormal(fd), R * aspect * 1.4, R * 0.35, rough=0.5)
    return {"kind": "hole" if sev > 1 else "slit", "location_ru": FACE_RU[f], "face": f,
            "center_cm": c.round(2).tolist(), "size_cm": round(2 * R * aspect, 1)}


def apply_wet(atlas, sev, rng, nrng):
    faces = rng.sample(["front", "right", "top"], [1, rng.randint(1, 2), rng.randint(2, 3)][sev - 1])
    cover = {}
    for f in faces:
        img = atlas.col[f]
        w, h = img.size
        m = Image.new("L", (w, h), 0)
        dr = ImageDraw.Draw(m)
        fd = atlas.fd[f]
        rr = [(0.15, 0.25), (0.25, 0.45), (0.45, 0.8)][sev - 1]
        for _ in range([1, rng.randint(2, 3), rng.randint(3, 5)][sev - 1]):
            R = rng.uniform(*rr) * min(fd[3], fd[4])
            u = rng.uniform(0, fd[3])
            v = rng.uniform(0, R * 0.6) if (f != "top" and rng.random() < 0.6) else rng.uniform(0, fd[4])
            dr.polygon(atlas.poly(f, ragged(u, v, R, rng, 40, rng.uniform(0.8, 1.6), rng.uniform(0, 3), 0.25)),
                       fill=255)
        ma = np.asarray(m.filter(ImageFilter.GaussianBlur(atlas.ppc * 0.8)), np.float32) / 255
        ma = ma + 0.25 * lowfreq(nrng, w, h, 12) * (ma > 0.05)  # рваный край только у пятна
        wet = (ma > 0.5).astype(np.float32)
        tide = np.asarray(Image.fromarray((wet * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5)),
                          np.float32) / 255 - wet
        a = np.asarray(img, np.float32)
        k = rng.uniform(0.55, 0.7)
        a = a * (1 - wet[..., None] * (1 - k) * np.array([1.0, 1.08, 1.2]))
        a = a * (1 - 0.45 * tide[..., None])
        atlas.col[f] = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        r = np.asarray(atlas.rough[f], np.float32) * (1 - 0.45 * wet)
        atlas.rough[f] = Image.fromarray(r.astype(np.uint8))
        cover[f] = round(float(wet.mean()), 3)
    return {"faces": faces, "coverage": cover, "location_ru": ", ".join(FACE_RU[f] for f in faces)}


def apply_opened(atlas, sev, rng, tape):
    other = rng.choice([t for t in TAPES if t[0] != tape[0]])
    L, W = atlas.L, atlas.W
    if sev == 1:  # переклеен: разрез + новый скотч другого цвета поверх
        draw_tape(atlas, *tape, rng)
        seam(atlas, 0.08)
        draw_tape(atlas, *other, rng, offset=rng.uniform(-1, 1), angle=rng.uniform(-3, 3),
                  width=rng.choice([4.8, 5.0, 7.5]))
        return {"kind": "переклеенный скотч", "flaps_deg": 0.0, "retape_color_ru": other[0]}
    # 2: скотч разрезан/сорван, клапаны приподняты; 3: скотч сорван, клапаны открыты
    draw_tape(atlas, *tape, rng, top_only=False)
    for _ in range([4, 8][sev - 2]):  # следы сорванного скотча — светлые задиры бумаги
        u = rng.uniform(0, L)
        blend_poly(atlas, "top", ragged(u, W / 2 + rng.uniform(-2, 2), rng.uniform(0.8, 2.5), rng, 14, 2.0,
                                        rng.uniform(-0.3, 0.3)), (220, 200, 165), 0.9, 220)
    seam(atlas, 0.15)
    angle = rng.uniform(8, 22) if sev == 2 else rng.uniform(60, 125)
    return {"kind": "скотч разрезан, клапаны приподняты" if sev == 2 else "скотч сорван, клапаны открыты",
            "flaps_deg": round(angle, 1)}


# ---------- Blender ----------

def make_mesh(name, verts, quads, uv, mat, smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata((verts * 0.01).tolist(), [], quads.tolist())
    lay = me.uv_layers.new(name="UVMap")
    lay.data.foreach_set("uv", uv[quads.ravel()].ravel())
    me.polygons.foreach_set("use_smooth", [smooth] * len(me.polygons))
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    return ob


def image_mat(name, col_path, rough_path=None, rough=0.8, bump=0.15, noise_scale=180.0, normal_path=None,
              uv_scale=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N, Lk = nt.nodes, nt.links.new
    bsdf = N["Principled BSDF"]
    tc = N.new("ShaderNodeTexCoord")
    mp = N.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (uv_scale, uv_scale, 1)
    Lk(tc.outputs["UV"], mp.inputs["Vector"])
    tex = N.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(col_path), check_existing=False)
    Lk(mp.outputs["Vector"], tex.inputs["Vector"])
    Lk(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if tex.image.depth == 32:
        Lk(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    if rough_path:
        rt = N.new("ShaderNodeTexImage")
        rt.image = bpy.data.images.load(str(rough_path), check_existing=False)
        rt.image.colorspace_settings.name = "Non-Color"
        Lk(mp.outputs["Vector"], rt.inputs["Vector"])
        Lk(rt.outputs["Color"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = rough
    if normal_path:
        nt_ = N.new("ShaderNodeTexImage")
        nt_.image = bpy.data.images.load(str(normal_path), check_existing=False)
        nt_.image.colorspace_settings.name = "Non-Color"
        Lk(mp.outputs["Vector"], nt_.inputs["Vector"])
        nm = N.new("ShaderNodeNormalMap")
        Lk(nt_.outputs["Color"], nm.inputs["Color"])
        Lk(nm.outputs["Normal"], bsdf.inputs["Normal"])
    elif bump:
        noise = N.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = noise_scale
        Lk(tc.outputs["Object"], noise.inputs["Vector"])
        b = N.new("ShaderNodeBump")
        b.inputs["Strength"].default_value = bump
        b.inputs["Distance"].default_value = 0.002
        Lk(noise.outputs["Fac"], b.inputs["Height"])
        Lk(b.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def color_mat(name, rgb, rough=0.85):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = [(c / 255) ** 2.2 for c in rgb] + [1]
    b.inputs["Roughness"].default_value = rough
    return m


def clear_scene():
    for ob in list(bpy.data.objects):
        if ob.type in ("MESH", "LIGHT"):
            bpy.data.objects.remove(ob, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.lights):
        for x in list(coll):
            if x.users == 0:
                coll.remove(x)


# ---------- сцена ----------

def place_label(atlas, lab, rng, faces):
    """Выбрать грань и позицию этикетки. Возвращает dict с гранью, (u0,v0,u1,v1), углом поворота 0/90 и масштабом."""
    lw, lh = lab["size_mm"][0] / 10, lab["size_mm"][1] / 10
    best = None
    for f in rng.sample(faces, len(faces)):
        fd = atlas.fd[f]
        for rot in rng.sample([0, 90], 2):
            w, h = (lw, lh) if rot == 0 else (lh, lw)
            s = min(1.0, (fd[3] - 2) / w, (fd[4] - 2) / h)
            if best is None or s > best[0] + 0.05:
                best = (s, f, rot, w, h)
        if best[0] >= 0.85:
            break
    s, f, rot, w, h = best
    fd = atlas.fd[f]
    w, h = w * s, h * s
    u0 = rng.uniform(1, max(1, fd[3] - w - 1))
    v0 = rng.uniform(1, max(1, fd[4] - h - 1))
    return {"face": f, "uv_rect_cm": [u0, v0, u0 + w, v0 + h], "rot": rot, "scale": round(s, 3)}


def label_mesh(atlas, pl, disp, png, flap_fn):
    fd = atlas.fd[pl["face"]]
    u0, v0, u1, v1 = pl["uv_rect_cm"]
    P, U, V, quads = grid(fd, u0, u1, v0, v1, 1.0)
    P = P + fnormal(fd) * 0.08
    s = (U - u0) / (u1 - u0)
    t = (V - v0) / (v1 - v0)
    uv = np.stack([s, t], 1) if pl["rot"] == 0 else np.stack([1 - t, s], 1)  # rot 90: текст вдоль av
    P = flap_fn(disp(P), V if pl["face"] == "top" else None)
    return P, quads, uv


def build_scene(i, lab, rng, nrng, tmp, args, assets):
    L, W, H = lab["fields"]["dimensions_cm"]
    disp = Displace(rng.randint(0, 10**6))
    cname, crgb, _ = rng.choices(BOX_COLORS, [c[2] for c in BOX_COLORS])[0]
    crgb = tuple(int(c * rng.uniform(0.93, 1.07)) for c in crgb)
    tape = rng.choice(TAPES)
    atlas = Atlas(L, W, H, crgb, nrng)
    cls, cls_ru = rng.choices(CLASSES, args.class_weights)[0]
    sev = 0 if cls == "intact" else rng.randint(1, 3)

    # этикетка (при открытых клапанах не на верхней грани)
    faces = ["front", "right"] + ([] if cls == "opened" and sev >= 2 else ["top"])
    pl = place_label(atlas, lab, rng, faces)
    avoid = {pl["face"]: pl["uv_rect_cm"], "top_ok": not (cls == "opened" and sev >= 2)}

    marks = markings(atlas, rng)
    dmg = {}
    flaps = 0.0
    if cls == "opened":
        dmg = apply_opened(atlas, sev, rng, tape)
        flaps = dmg["flaps_deg"]
    else:
        draw_tape(atlas, *tape, rng)
        seam(atlas)
    if cls == "dent":
        dmg = apply_dent(atlas, disp, sev, rng, L, W, H)
    elif cls == "tear":
        dmg = apply_tear(atlas, disp, sev, rng, avoid)
    elif cls == "wet":
        dmg = apply_wet(atlas, sev, rng, nrng)
    if sev:
        dmg["location_ru"] = dmg.get("location_ru", FACE_RU["top"])

    col_p, rough_p = tmp / f"box_{i}.png", tmp / f"box_{i}_r.png"
    atlas.save(col_p, rough_p)
    box_mat = image_mat("box", col_p, rough_p, bump=0.12)
    inner_rgb = (160, 120, 80) if cname == "белый" else tuple(int(c * 0.85) for c in crgb)
    inner_mat = color_mat("inner", inner_rgb, 0.9)

    z0 = H / 2  # коробка стоит на полу
    l, w, h = L / 2, W / 2, H / 2

    def flap_fn(P, V):
        if V is None or flaps == 0:
            return P + [0, 0, z0]
        out = P.copy()
        a, b = V <= W / 2, V > W / 2
        out[a] = open_flap(P[a], -1, flaps, w, h)
        out[b] = open_flap(P[b], 1, flaps, w, h)
        return out + [0, 0, z0]

    verts, quads, uvs, off = [], [], [], 0
    for f, fd in atlas.fd.items():
        parts = [(0, fd[4] / 2), (fd[4] / 2, fd[4])] if f == "top" else [(0, fd[4])]
        for v0, v1 in parts:
            P, U, V, q = grid(fd, 0, fd[3], v0, v1, args.mesh_step)
            P = flap_fn(disp(P), V if f == "top" else None)
            verts.append(P), quads.append(q + off), uvs.append(atlas.uv(f, U, V))
            off += len(P)
    box = make_mesh("box", np.concatenate(verts), np.concatenate(quads), np.concatenate(uvs), box_mat)

    # внутренняя стенка (видна в разрывах и при открытых клапанах) + торец стенок
    t = 0.5
    ifd = faces_def(L - 2 * t, W - 2 * t, H - t)
    verts, quads, off = [], [], 0
    for f, fd in ifd.items():
        if f == "top":
            continue
        P, U, V, q = grid(fd, 0, fd[3], 0, fd[4], args.mesh_step * 1.5)
        P = disp(P + [0, 0, t / 2]) + [0, 0, z0]
        verts.append(P), quads.append(q + off)
        off += len(P)
    o = np.array([[-l, -w], [l, -w], [l, w], [-l, w]])
    i_ = o * [(l - t) / l, (w - t) / w]
    rim = np.concatenate([np.c_[o, np.full(4, h)], np.c_[i_, np.full(4, h)]]) + [0, 0, z0]
    verts.append(disp(rim - [0, 0, z0]) + [0, 0, z0])
    quads.append(np.array([(k, (k + 1) % 4, 4 + (k + 1) % 4, 4 + k) for k in range(4)]) + off)
    V_ = np.concatenate(verts)
    make_mesh("inner", V_, np.concatenate(quads), np.zeros((len(V_), 2)), inner_mat)

    # этикетка
    lab_png = Path(args.labels) / lab["image"]
    P, q, uv = label_mesh(atlas, pl, disp, lab_png, flap_fn)
    make_mesh("label", P, q, uv, image_mat("label", lab_png, rough=rng.uniform(0.3, 0.6), bump=0.05))
    label_world = P * 0.01
    label_n = fnormal(atlas.fd[pl["face"]])

    # пол, HDRI, доп. свет
    floor = rng.choice(assets["floors"])
    fm = image_mat("floor", floor, rough=0.8, bump=0, normal_path=str(floor).replace("_diff", "_nor"),
                   uv_scale=rng.uniform(2, 5))
    S = 300.0
    make_mesh("floor", np.array([[-S, -S, 0], [S, -S, 0], [S, S, 0], [-S, S, 0]], float), np.array([[0, 1, 2, 3]]),
              np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float), fm, smooth=False)
    hdri = rng.choice(assets["hdris"])
    hs, hr = rng.uniform(0.6, 2.0), rng.uniform(0, 2 * math.pi)
    bproc.world.set_world_background_hdr_img(str(hdri), strength=hs, rotation_euler=[0, 0, hr])
    extra = None
    if rng.random() < 0.5:
        lt = bproc.types.Light()
        lt.set_type("POINT")
        a = rng.uniform(0, 2 * math.pi)
        loc = [math.cos(a) * rng.uniform(1, 3), math.sin(a) * rng.uniform(1, 3), rng.uniform(1.5, 3)]
        lt.set_location(loc)
        e = rng.uniform(50, 400)
        lt.set_energy(e)
        lt.set_color([1, rng.uniform(0.85, 1), rng.uniform(0.7, 1)])
        extra = {"type": "point", "location_m": [round(x, 2) for x in loc], "energy_w": round(e, 1)}

    damage = {"class": cls, "class_ru": cls_ru, "severity": sev, "severity_ru": SEVERITY_RU[sev], **dmg}
    scene = {
        "scene_id": f"{i:06d}",
        "damage": damage,
        "box": {"size_cm": [L, W, H], "color_ru": cname, "color_rgb": list(crgb), "material_ru": "гофрокартон",
                "tape_ru": tape[0], "markings": marks, "flaps_open_deg": flaps},
        "label": {"source_json": f"{Path(args.labels).name}/{lab['id']}.json", "layout": lab["layout"],
                  "fields": lab["fields"], "face": pl["face"], "face_ru": FACE_RU[pl["face"]],
                  "scale": pl["scale"], "rotation_deg": pl["rot"]},
        "lighting": {"hdri": hdri.stem, "strength": round(hs, 2), "rotation_deg": round(math.degrees(hr), 1),
                     "extra_light": extra},
        "background": {"floor": Path(floor).stem.replace("_diff", "")},
    }
    if cls == "dent":
        dirs = [np.array(dmg["center_cm"]) / np.linalg.norm(dmg["center_cm"])]
    elif cls == "tear":
        dirs = [fnormal(atlas.fd[dmg["face"]])]
    elif cls == "wet":
        dirs = [fnormal(atlas.fd[f]) for f in dmg["faces"]]
    elif cls == "opened":
        dirs = [np.array([0, 0, 1.0])]
    else:
        dirs = []
    return scene, label_world, label_n, (L, W, H), dirs


def look(cam, target, roll):
    R = bproc.camera.rotation_from_forward_vec(np.asarray(target) - cam, inplane_rot=roll)
    return bproc.math.build_transformation_mat(cam, R)


def look_label(cam, target, right_dir, roll):
    f = np.asarray(target) - cam
    f /= np.linalg.norm(f)
    x = right_dir - (right_dir @ f) * f
    x /= np.linalg.norm(x)
    z = -f
    y = np.cross(z, x)
    R = np.stack([x, y, z], 1)
    c, s = math.cos(roll), math.sin(roll)
    R = R @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return bproc.math.build_transformation_mat(cam, R)


def render_view(pose, res, fov, rng, nrng, label_world, label_n, out_png):
    bproc.utility.reset_keyframes()
    bproc.camera.set_intrinsics_from_blender_params(fov, res, res, lens_unit="FOV", clip_start=0.01, clip_end=50)
    bproc.camera.add_camera_pose(pose)
    t0 = time.time()
    rgb = bproc.renderer.render()["colors"][0]
    dt = time.time() - t0
    img = Image.fromarray(rgb[..., :3])
    blur = rng.choice([0, 0, 0.5, 0.8, 1.2])
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    ns = rng.uniform(0, 4)
    a = np.asarray(img, np.float32) + nrng.normal(0, ns, (res, res, 1))
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(out_png)
    # bbox этикетки
    pts = bproc.camera.project_points(label_world, frame=0)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    full = max(1e-6, (x1 - x0) * (y1 - y0))
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(res - 1, x1), min(res - 1, y1)
    clipped = max(0, cx1 - cx0) * max(0, cy1 - cy0)
    cam = pose[:3, 3]
    facing = float(label_n @ (cam - label_world.mean(0))) > 0
    frac = clipped / full
    lbl = {"bbox_xyxy": [round(float(v), 1) for v in (cx0, cy0, cx1, cy1)], "visible_fraction": round(frac, 3),
           "facing_camera": facing, "visible": bool(facing and frac > 0.6)}
    return lbl, {"blur_radius": blur, "noise_std": round(ns, 2)}, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(HERE / "data/labels"))
    ap.add_argument("--out", default=str(HERE / "data/render"))
    ap.add_argument("--assets", default=str(HERE / "assets"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=["both", "overview", "label"], default="both")
    ap.add_argument("--res", type=int, default=768, help="overview")
    ap.add_argument("--label-res", type=int, default=1024, help="крупный план")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--mesh-step", type=float, default=1.0, help="шаг сетки коробки, см")
    ap.add_argument("--class-weights", type=float, nargs=5, default=[1, 1, 1, 1, 1])
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    assets = {"hdris": sorted(Path(args.assets, "hdri").glob("*.hdr")),
              "floors": sorted(Path(args.assets, "floor").glob("*_diff.jpg"))}
    assert assets["hdris"] and assets["floors"], "нет ассетов: python fetch_assets.py"

    bproc.init()
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for d in prefs.devices:  # только GPU — CPU в гибриде замедляет мелкие кадры
        d.use = d.type != "CPU"
    bproc.renderer.set_max_amount_of_samples(args.samples)
    bproc.renderer.set_noise_threshold(0.03)
    bproc.renderer.set_light_bounces(diffuse_bounces=2, glossy_bounces=2, max_bounces=4, transmission_bounces=0,
                                     transparent_max_bounces=8, volume_bounces=0)
    bpy.context.scene.view_settings.view_transform = "AgX"

    tmp = Path(tempfile.mkdtemp(prefix="boxes_"))
    stats = []
    for i in range(args.start, args.start + args.n):
        t_scene = time.time()
        rng = random.Random(args.seed * 1_000_003 + i)
        nrng = np.random.default_rng(args.seed * 1_000_003 + i)
        lab = json.loads(Path(args.labels, f"{i:06d}.json").read_text(encoding="utf-8"))
        clear_scene()
        scene, label_world, label_n, (L, W, H), dirs = build_scene(i, lab, rng, nrng, tmp, args, assets)
        center = np.array([0, 0, H / 2]) * 0.01
        R = 0.005 * math.sqrt(L * L + W * W + H * H)
        views = []
        if args.mode in ("both", "overview"):
            fov = math.radians(rng.uniform(35, 60))
            for _ in range(20):  # ракурс, из которого видно повреждение
                az, el = math.radians(rng.uniform(-80, -10)), math.radians(rng.uniform(15, 60))
                vd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
                dmg_cos = max([float(d @ vd) for d in dirs], default=1.0)
                if dmg_cos > 0.35:
                    break
            dist = R / math.sin(fov / 2) * rng.uniform(0.95, 1.3)
            cam = center + dist * vd
            target = center + np.array([rng.gauss(0, 0.1), rng.gauss(0, 0.1), rng.gauss(0, 0.1)]) * R
            views.append(("overview", look(cam, target, rng.uniform(-0.1, 0.1)), args.res, fov,
                          {"azimuth_deg": round(math.degrees(az), 1), "elevation_deg": round(math.degrees(el), 1),
                           "damage_visible": bool(dmg_cos > 0.2) if dirs else None}))
        if args.mode in ("both", "label"):
            fov = math.radians(rng.uniform(30, 50))
            lc = label_world.mean(0)
            span = np.linalg.norm(label_world.max(0) - label_world.min(0))
            dist = (span / 2 / 0.85) / math.tan(fov / 2)
            tilt = np.array([rng.gauss(0, 0.25), rng.gauss(0, 0.25), rng.gauss(0, 0.25)])
            d = label_n + tilt
            d /= np.linalg.norm(d)
            cam = lc + d * dist
            if cam[2] < 0.03:
                cam[2] = 0.03
            fd = faces_def(L, W, H)[scene["label"]["face"]]
            text_x = np.array(fd[1], float) if scene["label"]["rotation_deg"] == 0 else -np.array(fd[2], float)
            views.append(("label", look_label(cam, lc, text_x, rng.uniform(-0.2, 0.2)), args.label_res, fov, {}))
        build_s = time.time() - t_scene
        for view, pose, res, fov, extra in views:
            stem = f"{i:06d}_{view}"
            try:
                lbl, post, dt = render_view(pose, res, fov, rng, nrng, label_world, label_n, out / f"{stem}.png")
            except RuntimeError as ex:  # редкий OOM видеопамяти: пропускаем кадр, прогон не валим
                print(f"[scene {i}] {view} FAILED: {ex}", flush=True)
                continue
            cam = pose[:3, 3]
            rec = {"id": stem, "image": f"{stem}.png", "view": view, "resolution": [res, res], **scene}
            rec["damage"] = {**scene["damage"], "visible": extra.pop("damage_visible", None)}  # None: не оценивалось
            rec["label"] = {**scene["label"], **lbl}
            rec["camera"] = {"location_m": cam.round(4).tolist(), "rotation_matrix": pose[:3, :3].round(5).tolist(),
                             "fov_deg": round(math.degrees(fov), 2),
                             "distance_m": round(float(np.linalg.norm(cam - center)), 3), **extra}
            rec["post"] = post
            rec["render"] = {"samples": args.samples, "render_s": round(dt, 2)}
            (out / f"{stem}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            stats.append(dt)
        print(f"[scene {i}] {scene['damage']['class']}/{scene['damage']['severity']} build {build_s:.1f}s "
              f"total {time.time() - t_scene:.1f}s", flush=True)
    if stats:
        print(f"RENDER_STATS frames={len(stats)} mean_render_s={np.mean(stats):.2f}", flush=True)


if __name__ == "__main__":
    main()
