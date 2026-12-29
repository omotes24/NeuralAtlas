# shapes.py -- marks that are told apart without colour
def mark(p, x, y, kind, color, s=1.0, fill=True):
    a = 0.055 * s; o = f"{'fill' if fill else 'draw'}[{color}{'' if fill else ', line width=0.5pt, fill=white'}]"
    if kind == "o": p.add(f"\\{o} ({x:.3f},{y:.3f}) circle ({a:.3f}cm);")
    elif kind == "s": p.add(f"\\{o} ({x - a * .9:.3f},{y - a * .9:.3f}) rectangle ({x + a * .9:.3f},{y + a * .9:.3f});")
    elif kind == "t": p.add(f"\\{o} ({x - a * 1.15:.3f},{y - a * .85:.3f}) -- ({x + a * 1.15:.3f},{y - a * .85:.3f}) -- ({x:.3f},{y + a * 1.2:.3f}) -- cycle;")
    elif kind == "d": p.add(f"\\{o} ({x - a * 1.2:.3f},{y:.3f}) -- ({x:.3f},{y - a * 1.2:.3f}) -- ({x + a * 1.2:.3f},{y:.3f}) -- ({x:.3f},{y + a * 1.2:.3f}) -- cycle;")
    elif kind == "x": p.add(f"\\draw[{color}, line width=0.6pt] ({x - a * .9:.3f},{y - a * .9:.3f}) -- ({x + a * .9:.3f},{y + a * .9:.3f}) ({x - a * .9:.3f},{y + a * .9:.3f}) -- ({x + a * .9:.3f},{y - a * .9:.3f});")
    elif kind == "+": p.add(f"\\draw[{color}, line width=0.6pt] ({x - a * 1.1:.3f},{y:.3f}) -- ({x + a * 1.1:.3f},{y:.3f}) ({x:.3f},{y - a * 1.1:.3f}) -- ({x:.3f},{y + a * 1.1:.3f});")
