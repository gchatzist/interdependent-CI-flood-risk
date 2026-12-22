import glob
import os
import sqlite3
import numpy as np


# ===================================================
# --- 1. EASDn calcs
# ===================================================

FOLDER = r"2_Results/EASD/Dam"  # folder with service_loss_T0005.gpkg ... service_loss_T1000.gpkg
POP_FACTOR = 1  # population multiplier

SERVICES = {  # label: availability column (1 = available, 0 = lost)
    "Road": "road_availability",
    "Power": "power_availability",
    "Water": "water_availability",
    "Healthcare": "CI_OSMID_service", # replace OSMID with target node OSM ID
}

def easd(p, y):
    """Trapezoidal rule with the tails: constant to p = 0, linear to 0 at p = 1."""
    p_full = np.r_[0.0, p, 1.0]
    y_full = np.r_[y[0], y, 0.0]
    return np.sum(0.5 * (y_full[1:] + y_full[:-1]) * np.diff(p_full))


cols = ["No_services_lost", "pop_bld_in"] + list(SERVICES.values())
rps, N_comp, N_serv = [], [], []
for path in sorted(glob.glob(os.path.join(FOLDER, "service_loss_T*.gpkg"))):
    table = os.path.splitext(os.path.basename(path))[0]  # e.g. service_loss_T0005
    rp = int(table.split("_T")[-1])
    con = sqlite3.connect(path)
    data = np.array(con.execute(f'SELECT {", ".join(cols)} FROM "{table}"').fetchall(), float)
    con.close()
    lost = data[:, 0]
    people = POP_FACTOR * data[:, 1]
    rps.append(rp)
    N_comp.append([people[lost >= n].sum() for n in range(1, 5)])
    N_serv.append([people[data[:, 2 + k] == 0].sum() for k in range(len(SERVICES))])

rps = np.array(rps, float)
order = np.argsort(1 / rps)  # ascending p
rps = rps[order]
N_comp = np.array(N_comp)[order]
N_serv = np.array(N_serv)[order]
p = 1 / rps

names = list(SERVICES)
print("People without each service, and without at least n services:")
print(f"{'RP':>6} {'p':>7} " + " ".join(f"{s:>10}" for s in names)
      + " " + " ".join(f"{'n>=' + str(n):>8}" for n in range(1, 5)))
for i in range(len(rps)):
    print(f"{rps[i]:6.0f} {p[i]:7.4f} " + " ".join(f"{v:10.0f}" for v in N_serv[i])
          + " " + " ".join(f"{v:8.0f}" for v in N_comp[i]))

print("\nEASD per service (people / yr):")
for k, s in enumerate(names):
    print(f"  {s:11s} {easd(p, N_serv[:, k]):10.2f}")

print("\nComposite EASD (people / yr):")
for n in range(1, 5):
    print(f"  EASD{n} (>= {n} services lost) {easd(p, N_comp[:, n - 1]):10.2f}")
