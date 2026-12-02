"""Croissance de colonies de Dijkstra sur un maillage triangulaire (façon boîte de Petri).

Exemples :
    python petri_dijkstra.py --shape disk --nodes 3000 --seeds 8          # remplit tout le domaine
    python petri_dijkstra.py --shape square --nodes 2000 --seeds 5 --stop global
    python petri_dijkstra.py --save petri.gif
"""
import argparse
import heapq

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection, PolyCollection
from scipy.spatial import Delaunay


# --------------------------------------------------------------------------- maillage
def make_points(shape, n, rng):
    """~n points répartis uniformément (grille jitterée + bord) dans le carré [-1,1]² ou le disque unité."""
    if shape == "square":
        n_bnd = max(4, int(4 * np.sqrt(n)))
        n_int = max(1, n - n_bnd)
        k = int(np.ceil(np.sqrt(n_int)))
        h = 2.0 / (k + 1)
        g = np.linspace(-1 + h, 1 - h, k)
        X, Y = np.meshgrid(g, g)
        pts = np.c_[X.ravel(), Y.ravel()]
        pts += rng.uniform(-0.3 * h, 0.3 * h, pts.shape)
        pts = pts[rng.permutation(len(pts))[:n_int]]
        m = n_bnd // 4
        t = np.linspace(-1, 1, m, endpoint=False)
        bnd = np.vstack([np.c_[t, -np.ones(m)], np.c_[np.ones(m), t],
                         np.c_[-t, np.ones(m)], np.c_[-np.ones(m), -t]])
    elif shape == "disk":
        n_bnd = max(8, int(np.pi * np.sqrt(n)))
        n_int = max(1, n - n_bnd)
        # spirale de Fibonacci (sunflower) : répartition très homogène dans un disque
        i = np.arange(n_int) + 0.5
        r = np.sqrt(i / n_int) * (1 - 0.5 / np.sqrt(n))
        th = i * np.pi * (3 - np.sqrt(5))
        pts = np.c_[r * np.cos(th), r * np.sin(th)]
        h = 1.0 / np.sqrt(n)
        pts += rng.uniform(-0.2 * h, 0.2 * h, pts.shape)
        a = np.linspace(0, 2 * np.pi, n_bnd, endpoint=False)
        bnd = np.c_[np.cos(a), np.sin(a)]
    else:
        raise ValueError(f"forme inconnue : {shape}")
    return np.vstack([bnd, pts])


def build_mesh(shape, n, rng):
    pts = make_points(shape, n, rng)
    tri = Delaunay(pts).simplices
    edges = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    adj = [[] for _ in range(len(pts))]
    for a, b in edges:
        w = float(np.hypot(*(pts[a] - pts[b])))
        adj[a].append((b, w))
        adj[b].append((a, w))
    return pts, tri, edges, adj


# --------------------------------------------------------------------------- graines
def farthest_point_seeds(pts, k, rng):
    """Graines équiréparties par échantillonnage du point le plus éloigné."""
    first = int(np.argmin(np.linalg.norm(pts - pts.mean(0), axis=1))) if k == 1 else int(rng.integers(len(pts)))
    seeds = [first]
    d = np.linalg.norm(pts - pts[first], axis=1)
    for _ in range(k - 1):
        s = int(np.argmax(d))
        seeds.append(s)
        d = np.minimum(d, np.linalg.norm(pts - pts[s], axis=1))
    return seeds


# --------------------------------------------------------------------------- Dijkstra multiple
def grow_colonies(adj, seeds, stop):
    """Dijkstra simultanés depuis chaque graine, à la même « vitesse » (distance géodésique).

    stop = "global" : tout s'arrête dès qu'une colonie atteint un nœud déjà pris.
    stop = "colony" : une colonie (et celle qu'elle touche) arrête de croître au contact.
    stop = "none"   : chaque nœud pris bloque juste le front -> pavage de Voronoï complet.

    Retourne owner (colonie de chaque nœud, -1 sinon), dist, l'ordre de capture et les contacts.
    """
    n = len(adj)
    owner = np.full(n, -1)
    dist = np.full(n, np.inf)
    alive = [True] * len(seeds)
    heap = [(0.0, c, s) for c, s in enumerate(seeds)]
    heapq.heapify(heap)
    best = [dict() for _ in seeds]  # meilleure distance connue par colonie
    for c, s in enumerate(seeds):
        best[c][s] = 0.0
    order, contacts = [], []

    while heap:
        d, c, u = heapq.heappop(heap)
        if not alive[c] or d > best[c].get(u, np.inf):
            continue
        if owner[u] != -1:
            if owner[u] != c:  # nœud déjà pris par une autre colonie : contact !
                contacts.append((d, c, int(owner[u]), u))
                if stop == "global":
                    break
                if stop == "colony":
                    alive[c] = alive[owner[u]] = False
            continue
        owner[u], dist[u] = c, d
        order.append((d, u))
        for v, w in adj[u]:
            nd = d + w
            if owner[v] == -1 and nd < best[c].get(v, np.inf):
                best[c][v] = nd
                heapq.heappush(heap, (nd, c, v))
    return owner, dist, order, contacts


# --------------------------------------------------------------------------- animation
def animate(pts, tri, edges, seeds, owner, dist, order, contacts, frames, interval, save, shape, stop):
    k = len(seeds)
    cmap = plt.get_cmap("tab10" if k <= 10 else "tab20" if k <= 20 else "hsv", max(k, 1))
    colors = np.array([cmap(i % cmap.N) for i in range(k)])
    # teinte selon l'âge du nœud : clair au moment de sa capture, puis de plus en plus foncé
    base = colors[np.maximum(owner, 0), :3]
    light = base + (1.0 - base) * 0.5
    dark = base * 0.55
    grey = np.array([0.8, 0.8, 0.8, 1.0])
    t_end = order[-1][0] if order else 0.0
    times = np.linspace(0, t_end, frames)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect("equal")
    ax.axis("off")
    # arêtes au-dessus des cellules, en noir translucide pour rester visibles sur fond clair comme foncé
    ax.add_collection(LineCollection(pts[edges], colors=[(0, 0, 0, 0.3)], linewidths=0.5, zorder=2.5))
    # cellules duales : chaque triangle est découpé en 3 quadrilatères (sommet, milieu, centre, milieu),
    # chacun prenant la couleur de son sommet -> frontières lisses entre colonies
    P = pts[tri]                                   # (T, 3, 2)
    C = P.mean(axis=1)                             # centres
    M = (P + np.roll(P, -1, axis=1)) / 2           # M[:, i] = milieu de l'arête (i, i+1)
    quads, q_node = [], []
    for i in range(3):
        quads.append(np.stack([P[:, i], M[:, i], C, M[:, i - 1]], axis=1))
        q_node.append(tri[:, i])
    quads, q_node = np.concatenate(quads), np.concatenate(q_node)
    polys = PolyCollection(quads, facecolors=(1, 1, 1, 0), edgecolors="none", zorder=2)
    ax.add_collection(polys)
    sc = ax.scatter(pts[:, 0], pts[:, 1], s=4, c=[(0.8, 0.8, 0.8, 1)], zorder=3)
    ax.scatter(pts[seeds, 0], pts[seeds, 1], s=120, c=colors, marker="*",
               edgecolors="k", linewidths=0.8, zorder=5)
    # frontières : segment milieu -> centre pour chaque arête de triangle reliant deux colonies différentes
    segs, s_dist = [], []
    for i in range(3):
        a, b = tri[:, i], tri[:, (i + 1) % 3]
        cross = (owner[a] >= 0) & (owner[b] >= 0) & (owner[a] != owner[b])
        segs.append(np.stack([M[cross, i], C[cross]], axis=1))
        s_dist.append(np.maximum(dist[a[cross]], dist[b[cross]]))
    segs, f_dist = np.concatenate(segs), np.concatenate(s_dist)
    border = LineCollection(segs, colors="k", linewidths=1.2, zorder=4)
    ax.add_collection(border)
    if contacts and contacts[0][0] <= t_end and stop != "none":
        cpts = pts[[ct[3] for ct in contacts]]
        hits = ax.scatter(cpts[:, 0], cpts[:, 1], s=60, facecolors="none",
                          edgecolors="k", linewidths=1.5, zorder=6, visible=False)
        t_hits = np.array([ct[0] for ct in contacts])
    else:
        hits, t_hits = None, None
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    if shape == "disk":
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="k", lw=1, zorder=4))
    title = ax.set_title("")

    def update(i):
        t = times[i]
        taken = dist <= t
        age = np.clip((t - dist) / t, 0.0, 1.0) if t > 0 else np.zeros(len(pts))
        node_colors = np.tile(grey, (len(pts), 1))
        node_colors[taken, :3] = light[taken] + age[taken, None] * (dark[taken] - light[taken])
        sc.set_facecolors(node_colors)
        fc = np.zeros((len(quads), 4))
        full = dist[q_node] <= t
        fc[full] = node_colors[q_node[full]]
        fc[full, 3] = 0.85
        polys.set_facecolors(fc)
        ec = np.zeros((len(segs), 4))
        ec[f_dist <= t, 3] = 1.0
        border.set_colors(ec)
        artists = [sc, polys, border, title]
        if hits is not None:
            vis = t_hits <= t
            hits.set_visible(vis.any())
            hits.set_offsets(pts[[ct[3] for ct, v in zip(contacts, vis) if v]] if vis.any() else np.empty((0, 2)))
            artists.append(hits)
        title.set_text(f"{k} colonies de Dijkstra — rayon = {t:.3f} — nœuds pris : {taken.sum()}/{len(pts)}")
        return artists

    anim = FuncAnimation(fig, update, frames=frames, interval=interval, blit=False, repeat=False)
    if save:
        writer = "pillow" if save.endswith(".gif") else "ffmpeg"
        anim.save(save, writer=writer, fps=max(1, 1000 // interval))
        print(f"Animation enregistrée dans {save}")
    else:
        plt.show()
    return anim


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shape", choices=["square", "disk"], default="disk", help="forme du domaine")
    p.add_argument("--nodes", type=int, default=2000, help="nombre (approx.) de nœuds du maillage")
    p.add_argument("--seeds", type=int, default=6, help="nombre N de Dijkstra / colonies")
    p.add_argument("--stop", choices=["global", "colony", "none"], default="none",
                   help="none (défaut): au contact on continue ailleurs, jusqu'à ce que tous les nœuds soient pris ; "
                        "global: arrêt total au 1er contact ; colony: les colonies qui se touchent s'arrêtent")
    p.add_argument("--frames", type=int, default=120, help="nombre d'images de l'animation")
    p.add_argument("--interval", type=int, default=50, help="ms entre deux images")
    p.add_argument("--seed", type=int, default=0, help="graine aléatoire")
    p.add_argument("--save", default=None, help="fichier de sortie (.gif ou .mp4) au lieu d'afficher")
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    pts, tri, edges, adj = build_mesh(a.shape, a.nodes, rng)
    seeds = farthest_point_seeds(pts, a.seeds, rng)
    owner, dist, order, contacts = grow_colonies(adj, seeds, a.stop)

    print(f"Maillage : {len(pts)} nœuds, {len(tri)} triangles, {len(edges)} arêtes")
    print(f"{len(seeds)} colonies, {len(order)} nœuds capturés")
    if contacts:
        d, c1, c2, u = contacts[0]
        print(f"Premier contact : colonie {c1} touche colonie {c2} au nœud {u} (rayon {d:.4f})")
    animate(pts, tri, edges, seeds, owner, dist, order, contacts, a.frames, a.interval, a.save, a.shape, a.stop)


if __name__ == "__main__":
    main()
