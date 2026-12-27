import pymupdf

doc = pymupdf.open("data/uploads/Manual_PPAC2026_FR.pdf")
page = doc[8]
r = page.rect
clip = pymupdf.Rect(0, r.height * 0.10, r.width, r.height * 0.79)
pix = page.get_pixmap(dpi=120, clip=clip)
pix.save("page9_sans_legende.png")
print("OK : page9_sans_legende.png créé")