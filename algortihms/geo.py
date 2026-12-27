"""Latitude and longitude: checks, codes, projections, distances, directions and clusters. Pure numpy; no map files needed."""
import numpy as np
import pandas as pd

from algortihms.common import is_number, one, pick
from algortihms.derived import epoch_seconds

EARTH_KM = 6371.0088


def _coordinates(df, lat, lon):
    la, lo = one(df, lat, "latitude column"), one(df, lon, "longitude column")
    return la, lo, pd.to_numeric(df[la], errors="coerce").astype(float), pd.to_numeric(df[lo], errors="coerce").astype(float)


# ---------- checks ----------

PROBLEMS = ("outside the valid range", "exactly 0 and 0", "latitude and longitude look swapped", "has fewer than this many decimals", "outside a box",
            "not a number", "same point as the row above", "far from the middle of the others", "sign looks flipped", "repeated exactly many times")


def check_coordinates(df, lat="", lon="", problem="outside the valid range", action="flag", number=2, box=""):
    """Find coordinates that cannot be right, then flag, blank, fix or remove them."""
    if problem not in PROBLEMS:
        raise ValueError("unknown problem")
    if action not in ("flag", "blank", "swap latitude and longitude", "remove", "count only"):
        raise ValueError("unknown action")
    if not str(lat).strip() or not str(lon).strip():
        return df
    la, lo, x, y = _coordinates(df, lat, lon)
    have = x.notna() & y.notna()
    if problem == "outside the valid range":
        bad = have & ((x.abs() > 90) | (y.abs() > 180))
    elif problem == "exactly 0 and 0":
        bad = have & (x == 0) & (y == 0)
    elif problem == "latitude and longitude look swapped":
        bad = have & (x.abs() > 90) & (x.abs() <= 180) & (y.abs() <= 90)
        if have.sum() > 3:  # a pair that sits far from the others but close to them once swapped
            mx, my = x[have & ~bad].median(), y[have & ~bad].median()
            near = _haversine(x, y, mx, my)
            bad = bad | (have & (x.abs() <= 90) & (y.abs() <= 90) & (near > 1000) & (_haversine(y, x, mx, my) < near / 5))
    elif problem == "has fewer than this many decimals":
        text = df[[la, lo]].astype(str)
        decimals = lambda s: s.map(lambda v: len(v.split(".")[1].rstrip("0")) if isinstance(v, str) and "." in v else 0)
        bad = have & ((decimals(text[la]) < number) | (decimals(text[lo]) < number))
    elif problem == "outside a box":
        try:
            south, north, west, east = (float(v) for v in str(box).replace(";", ",").split(","))
        except ValueError:
            raise ValueError("write the box as: south, north, west, east (e.g. 8, 37, 68, 97)") from None
        bad = have & ~((x >= south) & (x <= north) & (y >= west) & (y <= east))
    elif problem == "not a number":
        bad = (df[la].notna() | df[lo].notna()) & ~have
    elif problem == "same point as the row above":
        bad = have & (x == x.shift()) & (y == y.shift())
    elif problem == "far from the middle of the others":
        mx, my = x[have].median(), y[have].median()
        distance = _haversine(x, y, mx, my)
        cut = distance[have].median() + 5 * (distance[have] - distance[have].median()).abs().median() * 1.4826
        bad = have & (distance > cut)
    elif problem == "sign looks flipped":
        mx, my = x[have].median(), y[have].median()
        near = _haversine(x, y, mx, my)
        for sx, sy in ((-1, 1), (1, -1), (-1, -1)):
            flipped = _haversine(sx * x, sy * y, mx, my)
            bad = have & (flipped < near / 5) & (near > 1000)
            if bad.any():
                break
        else:
            bad = pd.Series(False, index=df.index)
    else:  # repeated exactly many times
        key = x.round(6).astype(str) + "," + y.round(6).astype(str)
        bad = have & (key.map(key[have].value_counts()) >= max(int(number), 2))
    bad = bad.fillna(False).to_numpy(dtype=bool)
    out = df.copy()
    if action == "flag":
        out[f"{la}_{lo}_problem"] = bad.astype(int)
    elif action == "blank":
        out.loc[bad, [la, lo]] = np.nan
    elif action == "swap latitude and longitude":
        out.loc[bad, [la, lo]] = df.loc[bad, [lo, la]].to_numpy()
    elif action == "remove":
        out = out[~bad]
    out.attrs["note"] = f"{int(bad.sum())} rows: {problem}"
    return out


# ---------- codes and projections ----------

def _geohash(la, lo, precision):
    letters = "0123456789bcdefghjkmnpqrstuvwxyz"
    out = []
    for a, b in zip(la, lo):
        if np.isnan(a) or np.isnan(b) or abs(a) > 90 or abs(b) > 180:
            out.append(None)
            continue
        lat_range, lon_range, bits, bit, ch, even, code = [-90.0, 90.0], [-180.0, 180.0], [16, 8, 4, 2, 1], 0, 0, True, []
        while len(code) < precision:
            rng, value = (lon_range, b) if even else (lat_range, a)
            mid = (rng[0] + rng[1]) / 2
            if value >= mid:
                ch |= bits[bit]
                rng[0] = mid
            else:
                rng[1] = mid
            even = not even
            if bit < 4:
                bit += 1
            else:
                code.append(letters[ch])
                bit, ch = 0, 0
        out.append("".join(code))
    return out


def _plus_code(la, lo):
    """Open Location Code with 10 digits (about 14 m)."""
    alphabet = "23456789CFGHJMPQRVWX"
    out = []
    for a, b in zip(la, lo):
        if np.isnan(a) or np.isnan(b) or abs(a) > 90 or abs(b) > 180:
            out.append(None)
            continue
        a = min(a, 90 - 1e-9)
        lat = int(np.floor((a + 90) * 8000 + 1e-7))
        lon = int(np.floor(((b + 180) % 360) * 8000 + 1e-7))
        code = ""
        for _ in range(5):  # five pairs, from the 5th base-20 digit upwards
            code = alphabet[lon % 20] + code
            code = alphabet[lat % 20] + code
            lat //= 20
            lon //= 20
        out.append(code[:8] + "+" + code[8:])
    return out


def _maidenhead(la, lo):
    out = []
    for a, b in zip(la, lo):
        if np.isnan(a) or np.isnan(b) or abs(a) > 90 or abs(b) > 180:
            out.append(None)
            continue
        b, a = b + 180, min(a + 90, 179.999999)
        b = min(b, 359.999999)
        field = chr(65 + int(b // 20)) + chr(65 + int(a // 10))
        square = str(int(b % 20 // 2)) + str(int(a % 10 // 1))
        sub = chr(97 + int((b % 2) * 12)) + chr(97 + int((a % 1) * 24))
        out.append(field + square + sub)
    return out


def _utm(x, y):
    """UTM zone, easting and northing on WGS84 (Snyder's series, good to centimetres inside a zone)."""
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    zone = np.floor((y + 180) / 6) + 1
    zone = np.clip(zone, 1, 60)
    lon0 = np.radians((zone - 1) * 6 - 180 + 3)
    phi, lam = np.radians(x), np.radians(y)
    N = a / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    T, C, A = np.tan(phi) ** 2, ep2 * np.cos(phi) ** 2, (lam - lon0) * np.cos(phi)
    M = a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * phi - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * np.sin(2 * phi)
             + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * np.sin(4 * phi) - (35 * e2 ** 3 / 3072) * np.sin(6 * phi))
    easting = k0 * N * (A + (1 - T + C) * A ** 3 / 6 + (5 - 18 * T + T ** 2 + 72 * C - 58 * ep2) * A ** 5 / 120) + 500000
    northing = k0 * (M + N * np.tan(phi) * (A ** 2 / 2 + (5 - T + 9 * C + 4 * C ** 2) * A ** 4 / 24 + (61 - 58 * T + T ** 2 + 600 * C - 330 * ep2) * A ** 6 / 720))
    northing = np.where(x < 0, northing + 10_000_000, northing)
    return zone, easting, northing


def _haversine(la1, lo1, la2, lo2):
    p1, p2 = np.radians(la1), np.radians(la2)
    dphi, dlam = p2 - p1, np.radians(lo2) - np.radians(lo1)
    h = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def _bearing(la1, lo1, la2, lo2):
    p1, p2, dlam = np.radians(la1), np.radians(la2), np.radians(lo2) - np.radians(lo1)
    y = np.sin(dlam) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dlam)
    return (np.degrees(np.arctan2(y, x)) + 360) % 360


COMPASS = ("N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW")

METHODS = ("geohash", "plus code", "maidenhead locator", "UTM zone", "UTM easting (metres)", "UTM northing (metres)", "web mercator x (metres)", "web mercator y (metres)",
           "point on a unit sphere (x, y, z)", "grid cell of this size (km)", "rounded coordinates", "hemisphere", "antipode",
           "distance to a point (km)", "distance to a point (miles)", "distance by the law of cosines (km)", "distance on a flat map (km)", "distance by city blocks (km)",
           "distance to the second pair of columns (km)", "bearing to a point (degrees)", "compass direction to a point", "bearing to the second pair of columns",
           "distance to the row above (km)", "path length so far (km)", "speed from the row above (km/h)", "distance to the middle of all points (km)",
           "distance to the nearest other row (km)", "row number of the nearest other row", "rows within this distance (km)", "cluster of nearby points (DBSCAN)",
           "inside the box (south, north, west, east)")


def geo_features(df, lat="", lon="", method="geohash", lat2="", lon2="", point_lat=0.0, point_lon=0.0, size=5.0, time_column="", box=""):
    """Add columns computed from latitude and longitude."""
    if method not in METHODS:
        raise ValueError("unknown method")
    if not str(lat).strip() or not str(lon).strip():
        return df
    la, lo, x, y = _coordinates(df, lat, lon)
    out = df.copy()
    name = lambda suffix: f"{la}_{suffix}"
    valid = (x.abs() <= 90) & (y.abs() <= 180)
    xv, yv = x.where(valid), y.where(valid)
    if method in ("geohash", "plus code", "maidenhead locator"):
        values = {"geohash": lambda: _geohash(xv, yv, max(int(size), 1)), "plus code": lambda: _plus_code(xv, yv), "maidenhead locator": lambda: _maidenhead(xv, yv)}[method]()
        out[name(method.replace(" ", "_"))] = values
    elif method in ("UTM zone", "UTM easting (metres)", "UTM northing (metres)"):
        zone, easting, northing = _utm(xv.to_numpy(), yv.to_numpy())
        if method == "UTM zone":
            band = np.array(list("CDEFGHJKLMNPQRSTUVWXX"))[np.clip(((xv.fillna(0).to_numpy() + 80) // 8).astype(int), 0, 20)]
            out[name("utm_zone")] = [f"{int(z)}{b}" if pd.notna(v) else None for z, b, v in zip(zone, band, xv)]
        else:
            out[name("utm_easting" if "easting" in method else "utm_northing")] = easting if "easting" in method else northing
    elif method == "web mercator x (metres)":
        out[name("mercator_x")] = np.radians(yv) * 6378137.0
    elif method == "web mercator y (metres)":
        out[name("mercator_y")] = np.log(np.tan(np.pi / 4 + np.radians(xv.clip(-85.05, 85.05)) / 2)) * 6378137.0
    elif method == "point on a unit sphere (x, y, z)":
        p, l = np.radians(xv), np.radians(yv)
        out[name("sphere_x")], out[name("sphere_y")], out[name("sphere_z")] = np.cos(p) * np.cos(l), np.cos(p) * np.sin(l), np.sin(p)
    elif method == "grid cell of this size (km)":
        step = max(float(size), 0.001)
        row = np.floor(xv * 111.195 / step)
        col = np.floor(yv * 111.195 * np.cos(np.radians(xv)).clip(lower=1e-6) / step)
        out[name("grid_cell")] = [f"{int(r)}_{int(c)}" if pd.notna(r) and pd.notna(c) else None for r, c in zip(row, col)]
    elif method == "rounded coordinates":
        out[la], out[lo] = x.round(int(size)), y.round(int(size))
    elif method == "hemisphere":
        out[name("hemisphere")] = [(("N" if a >= 0 else "S") + ("E" if b >= 0 else "W")) if pd.notna(a) and pd.notna(b) else None for a, b in zip(xv, yv)]
    elif method == "antipode":
        out[name("antipode")] = -xv
        out[lo + "_antipode"] = ((yv + 180 + 180) % 360) - 180
    elif method in ("distance to a point (km)", "distance to a point (miles)", "distance by the law of cosines (km)", "distance on a flat map (km)", "distance by city blocks (km)"):
        pl, po = float(point_lat), float(point_lon)
        if method == "distance by the law of cosines (km)":
            c = np.sin(np.radians(xv)) * np.sin(np.radians(pl)) + np.cos(np.radians(xv)) * np.cos(np.radians(pl)) * np.cos(np.radians(yv - po))
            d = EARTH_KM * np.arccos(np.clip(c, -1, 1))
        elif method == "distance on a flat map (km)":
            d = EARTH_KM * np.sqrt((np.radians(xv - pl)) ** 2 + (np.cos(np.radians((xv + pl) / 2)) * np.radians(((yv - po + 180) % 360) - 180)) ** 2)
        elif method == "distance by city blocks (km)":
            d = _haversine(xv, yv, pl, yv) + _haversine(pl, yv, pl, po)
        else:
            d = _haversine(xv, yv, pl, po)
        if "miles" in method:
            d = d * 0.621371
        out[name("distance_miles" if "miles" in method else "distance_km")] = d
    elif method in ("distance to the second pair of columns (km)", "bearing to the second pair of columns"):
        _, _, x2, y2 = _coordinates(df, lat2, lon2)
        out[name("distance_to_pair_km" if method.startswith("distance") else "bearing_to_pair")] = _haversine(xv, yv, x2, y2) if method.startswith("distance") else _bearing(xv, yv, x2, y2)
    elif method == "bearing to a point (degrees)":
        out[name("bearing")] = _bearing(xv, yv, float(point_lat), float(point_lon))
    elif method == "compass direction to a point":
        b = _bearing(xv, yv, float(point_lat), float(point_lon))
        out[name("direction")] = [COMPASS[int(((v + 11.25) % 360) // 22.5)] if pd.notna(v) else None for v in b]
    elif method in ("distance to the row above (km)", "path length so far (km)", "speed from the row above (km/h)"):
        step = _haversine(xv.shift(), yv.shift(), xv, yv)
        if method == "distance to the row above (km)":
            out[name("step_km")] = step
        elif method == "path length so far (km)":
            out[name("path_km")] = step.fillna(0).cumsum()
        else:
            when = df[one(df, time_column, "time column")]
            seconds = epoch_seconds(when if pd.api.types.is_datetime64_any_dtype(when) else pd.to_datetime(when, errors="coerce", format="mixed"))
            hours = seconds.diff() / 3600
            out[name("speed_kmh")] = (step / hours.where(hours > 0)).to_numpy()
    elif method == "distance to the middle of all points (km)":
        p, l = np.radians(xv.dropna()), np.radians(yv.dropna())
        cx, cy, cz = (np.cos(p) * np.cos(l)).mean(), (np.cos(p) * np.sin(l)).mean(), np.sin(p).mean()
        mid_lat, mid_lon = np.degrees(np.arctan2(cz, np.hypot(cx, cy))), np.degrees(np.arctan2(cy, cx))
        out[name("distance_to_middle_km")] = _haversine(xv, yv, mid_lat, mid_lon)
    elif method in ("distance to the nearest other row (km)", "row number of the nearest other row", "rows within this distance (km)"):
        from sklearn.neighbors import BallTree

        index = np.flatnonzero(valid.to_numpy())
        if len(index) > 200_000:
            raise ValueError("too many rows for this (over 200,000)")
        points = np.radians(np.column_stack([xv.to_numpy()[index], yv.to_numpy()[index]]))
        tree = BallTree(points, metric="haversine")
        if method == "rows within this distance (km)":
            counts = tree.query_radius(points, r=float(size) / EARTH_KM, count_only=True) - 1
            column = np.full(len(df), np.nan)
            column[index] = counts
            out[name("neighbours_within_km")] = column
        else:
            if len(index) < 2:
                out.attrs["note"] = "Not run: needs at least two valid points"
                return out
            distance, nearest = tree.query(points, k=2)
            column = np.full(len(df), np.nan)
            column[index] = distance[:, 1] * EARTH_KM if method.startswith("distance") else index[nearest[:, 1]] + 1
            out[name("nearest_km" if method.startswith("distance") else "nearest_row")] = column
    elif method == "cluster of nearby points (DBSCAN)":
        from sklearn.cluster import DBSCAN

        index = np.flatnonzero(valid.to_numpy())
        if len(index) > 100_000:
            raise ValueError("too many rows for this (over 100,000)")
        labels = np.full(len(df), np.nan)
        if len(index):
            points = np.radians(np.column_stack([xv.to_numpy()[index], yv.to_numpy()[index]]))
            labels[index] = DBSCAN(eps=max(float(size), 0.001) / EARTH_KM, min_samples=3, metric="haversine", algorithm="ball_tree").fit_predict(points)
        out[name("cluster")] = labels
        out.attrs["note"] = f"{len(set(labels[~np.isnan(labels)]) - {-1.0})} clusters; -1 is a point with too few neighbours within {size} km"
    else:  # inside the box
        try:
            south, north, west, east = (float(v) for v in str(box).replace(";", ",").split(","))
        except ValueError:
            out.attrs["note"] = "Not run: write the box as south, north, west, east"
            return out
        out[name("in_box")] = ((x >= south) & (x <= north) & (y >= west) & (y <= east)).astype(int)
    return out
