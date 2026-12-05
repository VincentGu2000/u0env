import cv2, glob, sys

base = sys.argv[1]
eps = sorted(glob.glob(base + "/episode*"), key=lambda p: int(p.rsplit("episode", 1)[1]))
u16 = u8 = nod = 0
for ep in eps:
    fs = sorted(glob.glob(ep + "/images/dcam/*.png"))
    if not fs:
        nod += 1
        continue
    d = cv2.imread(fs[0], cv2.IMREAD_UNCHANGED)
    if d is None:
        print(ep.split("/")[-1], "?")
        continue
    if d.dtype == "uint16":
        u16 += 1
    else:
        u8 += 1
print("episodes: %d  uint16: %d  uint8: %d  无dcam: %d" % (len(eps), u16, u8, nod))
for ep in eps:
    fs = sorted(glob.glob(ep + "/images/dcam/*.png"))
    if fs:
        d = cv2.imread(fs[0], cv2.IMREAD_UNCHANGED)
        if d is not None and d.dtype != "uint16":
            print("已是uint8:", ep)
            break
