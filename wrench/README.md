# Square + Hex Drive Toy Wrench

A chunky, kid-friendly L-shaped play wrench with **two driver ends**:

- a **hex drive** tip on the long arm
- a **square drive** tip on the short arm

Designed to lie flat on the print bed so it prints **without supports**.

## Files

| File | What it is |
| --- | --- |
| `square_hex_drive_wrench.stl` | Ready to upload/slice/print. |
| `square_hex_drive_wrench.scad` | Parametric OpenSCAD source — edit sizes and re-export. |
| `square_hex_drive_wrench.py` | Pure-Python generator that writes the STL (no dependencies). |

## Dimensions (defaults)

- Overall footprint: ~105 × 65 mm, 12 mm thick
- Square handle: 12 mm cross-section
- Hex drive tip: 10 mm across flats
- Square drive tip: 8 mm

## Printing tips (toybox friendly)

- **Orientation:** as-is — flat side down on the bed. No supports.
- **Material:** PLA or PETG.
- **Layer height:** 0.2 mm is plenty.
- **Infill:** 15–20% for a light toy; bump to 40%+ if you want it stiff enough
  to actually turn things.
- **Walls:** 3 perimeters for durable little hands.

## Changing the size

Easiest: open `square_hex_drive_wrench.scad` in OpenSCAD, edit the parameters at
the top, press **F6** to render, then **Export → STL**.

No OpenSCAD? Edit the parameters at the top of `square_hex_drive_wrench.py` and
run:

```bash
python3 square_hex_drive_wrench.py
```

It regenerates `square_hex_drive_wrench.stl` (standard library only).
