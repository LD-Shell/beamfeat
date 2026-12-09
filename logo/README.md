# beamfeat logo

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="svg/beamfeat-logo-dark.svg">
  <img alt="beamfeat" src="svg/beamfeat-logo.svg" width="300">
</picture>

A torch whose beam picks out two features and leaves two in the dark.

## Which file

| Drawing | Use it on |
| --- | --- |
| `beamfeat-logo` | light backgrounds |
| `beamfeat-logo-dark` | dark backgrounds |
| `beamfeat-logo-white` | the indigo brand colour |
| `beamfeat-mark`, `beamfeat-mark-dark`, `beamfeat-mark-white` | the same three without the name, where space is short |
| `beamfeat-icon` | app and site icons and avatars: the mark on an indigo tile |

Below 24 px tall, use the mark or the icon: the name is too small to read.

Every drawing comes in each format:

| Folder | Format | For |
| --- | --- | --- |
| `svg/` | SVG, vector | web pages, and the source of all the other files |
| `pdf/` | PDF, vector | print, LaTeX and Illustrator |
| `png/` | PNG, transparent, 256 and 1024 px tall | slides and documents |
| `psd/` | Photoshop, one layer per part, 1024 px tall | editing; for larger sizes, place the SVG or PDF as a smart object |

`png/beamfeat-social-preview.png` (1280 × 640) is the image shown when the
repository is linked: GitHub, Settings, General, Social preview.

## Colours

| | |
| --- | --- |
| Indigo | `#3f51b5` |
| Light indigo, on dark | `#8c9eff` |
| Beam | `#ffb300` on light, `#ffc107` on dark, white on indigo |
| Lit features on indigo | `#ffca28` |
| Name | `#1b1e2b` on light, `#e6edf3` on dark, white on indigo |

The name is Roboto Medium converted to outlines, so no font is needed.

## Use

Leave clear space of a quarter of the mark's height around it. Don't
stretch, recolour, rotate or crop it.

## Rebuilding

`build.py` makes the PDF, PNG and Photoshop files, and the docs' header logo
and favicon, from the drawings in `svg/`:

```bash
pip install cairosvg pillow "psd-tools[composite]"
python logo/build.py
```
