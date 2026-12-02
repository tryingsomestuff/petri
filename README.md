# Petri-dish Dijkstra

Animated simulation of N Dijkstra searches growing simultaneously on a triangular mesh, like bacterial colonies in a Petri dish.

| Disk – 6 colonies | Square – 10 colonies |
|:---:|:---:|
| ![Disk, 6 colonies](media/petri_disk.gif) | ![Square, 10 colonies](media/petri_square.gif) |

A higher-resolution video (4000 nodes, 8 colonies) is available as an MP4: [media/petri_disk.mp4](media/petri_disk.mp4).

## How it works

1. **Mesh** – A square (`[-1,1]²`) or a unit disk is filled with roughly `--nodes` evenly spread points: a jittered grid for the square, a Fibonacci spiral for the disk, plus points on the boundary. The points are triangulated with Delaunay. Each edge weight is its Euclidean length.
2. **Seeds** – N start nodes are spread evenly by farthest-point sampling: each new seed is the node farthest from the seeds already chosen.
3. **Growth** – All N Dijkstra searches share one priority queue, so every colony grows at the same speed (geodesic radius). A node belongs to the first colony that reaches it. A colony that reaches a node already owned by another colony has made **contact**.
4. **Stop rule** (`--stop`):
   - `none` (default): on contact, only that front is blocked. Colonies keep growing elsewhere until every node is taken, which gives a geodesic Voronoi partition.
   - `global`: everything stops at the first contact.
   - `colony`: the two colonies that touch stop, and the others keep growing.
5. **Animation** – Each colony has its own colour, and both nodes and their dual cells are shaded by age: a node is light when it is captured and darkens as the animation goes on, so the growth front is always the lightest part and the area around the seed the darkest. Each triangle is split into three dual cells, one per vertex, so colonies fill the area smoothly. Black lines show the borders between colonies, stars mark the seeds and, in `global`/`colony` mode, circles mark the contact points.

## Requirements

- Python 3
- `numpy`, `scipy`, `matplotlib`
- `pillow` to export a GIF, or `ffmpeg` to export an MP4

```bash
pip install numpy scipy matplotlib pillow
```

## Usage

```bash
python petri_dijkstra.py                                   # disk, 2000 nodes, 6 colonies
python petri_dijkstra.py --shape square --nodes 3000 --seeds 10
python petri_dijkstra.py --stop global                     # stop at the first contact
python petri_dijkstra.py --save petri.gif                  # export instead of showing a window
python petri_dijkstra.py --save petri.mp4 --frames 200
```

| Option       | Default | Description                                               |
|--------------|---------|-----------------------------------------------------------|
| `--shape`    | `disk`  | Domain: `square` or `disk`                                |
| `--nodes`    | `2000`  | Approximate number of mesh nodes                          |
| `--seeds`    | `6`     | Number N of Dijkstra searches (colonies)                  |
| `--stop`     | `none`  | Stop rule: `none`, `global` or `colony`                   |
| `--frames`   | `120`   | Number of animation frames                                |
| `--interval` | `50`    | Delay between frames (ms)                                 |
| `--seed`     | `0`     | Random seed for the mesh jitter and the first seed node   |
| `--save`     | –       | Output file (`.gif` or `.mp4`) instead of a live window   |

The script also prints mesh statistics, the number of captured nodes and where the first contact happened.
