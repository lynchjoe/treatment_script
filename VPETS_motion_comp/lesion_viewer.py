"""Interactive 3D view of the lesions of a pre / post lesion scan, with a damage-threshold slider.

Writes one self-contained HTML page (plotly.js from its CDN; the data is inside the page). Each
lesion is an isosurface of the smoothed damage map (pre - post grey levels, lesion_figure.py) in a
window around its stated lateral position, with the prescribed cube as a wire box. The slider sets
the isosurface level, i.e. what counts as damage; the page shows, per lesion, the volume of the
voxels above it in that lesion's window (ALL voxels above the level in the window, not one connected
region, so at a low level it includes speckle noise). Drag rotates, scroll zooms, shift-drag pans.

The damage map comes from ``lesion_figure.damage_volume`` (the aligned stack and a GE sidecar) or
from a cache written with ``--save-damage`` (the map is small; the aligned stack is not).

    ~/.venvs/vpets_in_vitro/bin/python lesion_viewer.py --aligned A.aligned.npz --sidecar P.ge.json \\
        --save-damage damage.npz --out viewer.html --lesion -30 "Uncompensated" "119 s" --lesion 0 "Gated" "684 s"
    ~/.venvs/vpets_in_vitro/bin/python lesion_viewer.py --damage damage.npz --out viewer.html --lesion ...
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

import lesion_figure as LF

VIEW_BLOCK          = 2                                   # damage voxels averaged per viewer voxel (~0.9-1 mm)
WINDOW_HALF_LAT_MM  = 14.0                                # mm, lateral half-width of a lesion's window
WINDOW_Y_MM         = (-30.0, 30.0)                       # mm, window along the scan (motion) axis
WINDOW_DEPTH_MM     = (58.0, 96.0)                        # mm, window in depth
THR_RANGE           = (4.0, 45.0)                         # grey levels, slider range
THR_START           = LF.DAMAGE_THR                       # grey levels, slider start
PLOTLY_JS           = "https://cdn.plot.ly/plotly-2.35.2.min.js"

PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<script src="__PLOTLY__"></script>
<style>
 body{margin:0;background:#0b0f17;color:#e8eaf0;font-family:-apple-system,Helvetica,Arial,sans-serif}
 #head{padding:14px 22px 4px 22px} h1{font-size:19px;margin:0 0 4px 0} #sub{color:#aab;font-size:13px}
 #bar{padding:8px 22px;display:flex;align-items:center;gap:16px;flex-wrap:wrap}
 #thr{width:420px} #val{font-size:17px;font-weight:700;min-width:150px}
 #vols{display:flex;gap:22px;flex-wrap:wrap;font-size:14px} .v b{font-size:16px}
 #plot{width:100vw;height:calc(100vh - 150px)} label{color:#aab;font-size:13px}
</style></head><body>
<div id="head"><h1>__TITLE__</h1><div id="sub">__SUBTITLE__</div></div>
<div id="bar"><label for="thr">damage threshold (drop in B-mode grey level, after minus before)</label>
 <input id="thr" type="range" min="__TMIN__" max="__TMAX__" step="0.5" value="__TSTART__">
 <span id="val"></span>
 <label><input id="boxes" type="checkbox" checked> prescribed cubes</label>
 <label>opacity <input id="op" type="range" min="0.15" max="1" step="0.05" value="0.6" style="width:120px"></label>
 <div id="vols"></div></div>
<div id="plot"></div>
<script>
const D = __DATA__;
const traces = [], isoIdx = [], boxIdx = [];
D.lesions.forEach((L, i) => {
  L.x = []; L.y = []; L.z = [];                       // the grid, in the order of L.v (y, depth, lateral)
  for (const yy of L.ay) for (const dd of L.ad) for (const ll of L.al) { L.x.push(ll); L.y.push(yy); L.z.push(dd); }
  isoIdx.push(traces.length);
  traces.push({type:'isosurface', x:L.x, y:L.y, z:L.z, value:L.v, isomin:D.thr, isomax:D.thr + 0.01,      // one surface, at the threshold
   
    surface:{count:1, fill:1}, caps:{x:{show:false}, y:{show:false}, z:{show:false}}, opacity:0.6, showscale:false,
    colorscale:[[0, L.color], [1, L.color]], name:L.name, hoverinfo:'name',
    lighting:{ambient:0.55, diffuse:0.8, specular:0.25, roughness:0.6}, lightposition:{x:200, y:-300, z:-400}});
  const h = D.cube / 2, c = [L.lat, 0, D.focus], e = [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]];
  const o = [0,1,2,3,0,4,5,1,5,6,2,6,7,3,7,4];
  boxIdx.push(traces.length);
  traces.push({type:'scatter3d', mode:'lines', x:o.map(k => c[0] + h*e[k][0]), y:o.map(k => c[1] + h*e[k][1]),
    z:o.map(k => c[2] + h*e[k][2]), line:{color:'#ffffff', width:3}, hoverinfo:'skip', showlegend:false});
  traces.push({type:'scatter3d', mode:'text', x:[L.lat], y:[0], z:[D.zlim[0] + 3], text:['<b>' + L.name + '</b><br>' + L.label],
    textfont:{color:L.color, size:15}, hoverinfo:'skip', showlegend:false});
});
const ax = t => ({title:{text:t, font:{color:'#aab'}}, color:'#889', gridcolor:'rgba(255,255,255,0.08)',
  backgroundcolor:'#0f141d', showbackground:true, zerolinecolor:'rgba(255,255,255,0.15)'});
const layout = {paper_bgcolor:'#0b0f17', margin:{l:0, r:0, t:0, b:0}, showlegend:false,
  scene:{xaxis:Object.assign(ax('lateral (mm)'), {range:D.xlim}), yaxis:Object.assign(ax('motion axis (mm)'), {range:D.ylim}),
    zaxis:Object.assign(ax('depth (mm)'), {range:[D.zlim[1], D.zlim[0]]}), aspectmode:'data',
    camera:{eye:{x:-0.55, y:-1.9, z:0.75}, up:{x:0, y:0, z:1}}}};
Plotly.newPlot('plot', traces, layout, {responsive:true, displaylogo:false});
function volumes(t) {
  document.getElementById('vols').innerHTML = D.lesions.map(L => {
    let n = 0; for (let k = 0; k < L.v.length; k++) if (L.v[k] > t) n++;
    return '<span class="v" style="color:' + L.color + '">' + L.name.replace(/<br>/g, ' ') + ': <b>' + (n * D.voxel_mm3 / 1000).toFixed(2) + ' cm&sup3;</b></span>';
  }).join('');
}
function setThr(t) { document.getElementById('val').textContent = t.toFixed(1) + ' grey levels'; volumes(t); Plotly.restyle('plot', {isomin:t, isomax:t + 0.01}, isoIdx); }
document.getElementById('thr').addEventListener('input', e => setThr(parseFloat(e.target.value)));
document.getElementById('boxes').addEventListener('change', e => Plotly.restyle('plot', {visible:e.target.checked}, boxIdx));
document.getElementById('op').addEventListener('input', e => Plotly.restyle('plot', {opacity:parseFloat(e.target.value)}, isoIdx));
setThr(D.thr);
</script></body></html>
"""


def save_damage(vol: dict, path: str) -> None:
    """Write a damage map (lesion_figure.damage_volume) as a cache; never overwrites.

    :param vol: damage_volume output
    :type vol: dict
    :param path: .npz to create
    :type path: str
    :rtype: None
    """
    if os.path.exists(path):
        raise FileExistsError(f"{path} exists; never overwritten")
    np.savez_compressed(path, damage=vol["damage"].astype(np.float32), y_mm=vol["y_mm"], depth_mm=vol["depth_mm"],
                        lat_mm=vol["lat_mm"], voxel_mm3=vol["voxel_mm3"])


def load_damage(path: str) -> dict:
    """:param path: cache written by save_damage
    :type path: str
    :returns: damage_volume's dict
    :rtype: dict
    """
    with np.load(path, allow_pickle=False) as z:
        return {"damage": z["damage"], "y_mm": z["y_mm"], "depth_mm": z["depth_mm"], "lat_mm": z["lat_mm"],
                "voxel_mm3": float(z["voxel_mm3"])}


def viewer_data(vol: dict, lesions: list[dict], thr: float = THR_START) -> dict:
    """The page's data: per lesion, the damage in its window on a coarser grid, as flat lists.

    :param vol: damage_volume output; axes (y, depth, lateral)
    :type vol: dict
    :param lesions: per lesion {"lat_mm", "name", "label", "color"}
    :type lesions: list of dict
    :param thr: starting threshold, grey levels
    :type thr: float
    :returns: JSON-serialisable dict read by PAGE
    :rtype: dict
    """
    b = VIEW_BLOCK
    d, y, dep, lat = vol["damage"], vol["y_mm"], vol["depth_mm"], vol["lat_mm"]
    n = [s // b * b for s in d.shape]
    d = d[:n[0], :n[1], :n[2]].reshape(n[0] // b, b, n[1] // b, b, n[2] // b, b).mean((1, 3, 5))   # (ny, nd, nl)
    y, dep, lat = (c[:m].reshape(m // b, b).mean(1) for c, m in zip((y, dep, lat), n))
    my = (y >= WINDOW_Y_MM[0]) & (y <= WINDOW_Y_MM[1])
    md = (dep >= WINDOW_DEPTH_MM[0]) & (dep <= WINDOW_DEPTH_MM[1])
    out = []
    for les in lesions:
        ml = np.abs(lat - les["lat_mm"]) <= WINDOW_HALF_LAT_MM
        sub = d[np.ix_(my, md, ml)]                                                            # (ny, nd, nl) grey levels
        out.append({"name": les["name"].replace("\n", "<br>"), "label": les["label"], "color": les["color"],
                    "lat": float(les["lat_mm"]), "vmax": float(sub.max()),
                    "ay": np.round(y[my], 2).tolist(), "ad": np.round(dep[md], 2).tolist(),
                    "al": np.round(lat[ml], 2).tolist(),
                    "v": np.round(sub.ravel().astype(np.float64), 1).tolist()})                                   # C order: y, depth, lateral
    lats = [les["lat_mm"] for les in lesions]
    return {"lesions": out, "thr": float(thr), "cube": LF.CUBE_MM, "focus": LF.FOCUS_DEPTH_MM,
            "voxel_mm3": float(vol["voxel_mm3"] * b ** 3),
            "xlim": [min(lats) - WINDOW_HALF_LAT_MM - 2, max(lats) + WINDOW_HALF_LAT_MM + 2],
            "ylim": list(WINDOW_Y_MM), "zlim": list(WINDOW_DEPTH_MM)}


def write_viewer(data: dict, path: str, title: str, subtitle: str) -> str:
    """:param data: viewer_data output
    :type data: dict
    :param path: .html to create (never overwritten)
    :type path: str
    :param title: page heading
    :type title: str
    :param subtitle: one line under it
    :type subtitle: str
    :returns: path
    :rtype: str
    """
    if os.path.exists(path):
        raise FileExistsError(f"{path} exists; never overwritten")
    page = PAGE
    for k, v in (("__TITLE__", title), ("__SUBTITLE__", subtitle), ("__PLOTLY__", PLOTLY_JS), ("__TMIN__", f"{THR_RANGE[0]:g}"),
                 ("__TMAX__", f"{THR_RANGE[1]:g}"), ("__TSTART__", f"{data['thr']:g}"), ("__DATA__", json.dumps(data))):
        page = page.replace(k, v)
    with open(path, "x") as f:
        f.write(page)
    return path


def main(argv: list[str] | None = None) -> str:
    """:param argv: command line (None = sys.argv[1:])
    :type argv: list of str or None
    :returns: path of the page written
    :rtype: str
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--aligned", help="lesion_scan.py align output (.aligned.npz); with --sidecar")
    ap.add_argument("--sidecar", help="GE sidecar (.ge.json) of the pre or post clip")
    ap.add_argument("--damage", help="damage-map cache (--save-damage of an earlier run) instead of --aligned / --sidecar")
    ap.add_argument("--save-damage", default=None, metavar="NPZ", help="also write the damage map as a cache")
    ap.add_argument("--lesion", nargs=3, action="append", required=True, metavar=("LAT_MM", "NAME", "LABEL"),
                    help="expected lateral position, name and label (e.g. the treatment time); repeat per lesion")
    ap.add_argument("--title", default="Lesions from the pre / post B-mode sweep")
    ap.add_argument("--subtitle", default="Surfaces: where the gel lost echogenicity by more than the threshold. "
                                          "White boxes: the prescribed cube. Drag to rotate, scroll to zoom.")
    ap.add_argument("--thr", type=float, default=THR_START, help="starting threshold, grey levels")
    ap.add_argument("--out", required=True, help="page to write (.html); never overwritten")
    a = ap.parse_args(argv)
    if (a.damage is None) == (a.aligned is None) or (a.aligned is not None and a.sidecar is None):
        ap.error("give --damage, or --aligned with --sidecar")
    vol = load_damage(a.damage) if a.damage else LF.damage_volume(a.aligned, a.sidecar)
    if a.save_damage:
        save_damage(vol, a.save_damage)
    lesions = [{"lat_mm": float(l), "name": n.replace("\\n", "\n"), "label": lab, "color": LF.COLORS[i % len(LF.COLORS)]}
               for i, (l, n, lab) in enumerate(a.lesion)]
    out = write_viewer(viewer_data(vol, lesions, a.thr), a.out, a.title, a.subtitle)
    print(f"{out} ({os.path.getsize(out) / 1e6:.1f} MB)")
    return out


if __name__ == "__main__":
    main()
