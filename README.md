# stl2drawings

turns an STL into wireframe patent-style drawings. visible edges solid, hidden edges dashed. one image per view.

## setup

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## use

```
.venv/bin/python stl2drawings.py path/to/model.stl -o out/model
```

writes 14 PNGs into `out/model/`:
- 6 ortho: front, back, left, right, top, bottom
- 8 isometrics: every front/back × left/right × top/bottom corner (e.g. `iso_FRT` = front-right-top)

## flags

- `--views front top iso_FRT` — only render specific views
- `--angle N` — smooth-merge dihedral threshold. default 5. lower (2-3) shows more curve detail, higher (10+) cleaner but loses fillets
- `--samples N` — HLR samples per edge. default 24. higher = more accurate visible/hidden split, slower
- `--ext svg` — output svg or pdf instead of png
- `--size 4 --dpi 300` — figure size / resolution

## notes

- big meshes are slow. body 08 (~115k faces) takes a while per view — pick a subset with `--views`
- if details look missing on a part, try `--angle 2` or `--angle 3`
