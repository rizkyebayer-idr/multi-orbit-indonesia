"""Shared constants, study sites and geometry helpers for the Indonesia orbit-choice study."""
import numpy as np

RE = 6378.137          # km, equatorial Earth radius
C_KMS = 299792.458     # km/s
H_GEO = 35786.0        # km
MU = 398600.4418       # km^3/s^2

# Representative study sites (lat, lon) covering all major island groups, the
# outermost border islands and the main rain-climate zones of Indonesia.
SITES = [
    ("Banda Aceh",  5.55,  95.32, "Sumatra"),
    ("Medan",       3.59,  98.67, "Sumatra"),
    ("Padang",     -0.95, 100.35, "Sumatra"),
    ("Batam",       1.13, 104.05, "Sumatra"),
    ("Palembang",  -2.98, 104.76, "Sumatra"),
    ("Jakarta",    -6.21, 106.85, "Java"),
    ("Surabaya",   -7.25, 112.75, "Java"),
    ("Denpasar",   -8.65, 115.22, "Bali-NT"),
    ("Kupang",    -10.18, 123.60, "Bali-NT"),
    ("Natuna",      3.94, 108.38, "Sumatra"),
    ("Pontianak",  -0.03, 109.33, "Kalimantan"),
    ("Balikpapan", -1.24, 116.85, "Kalimantan"),
    ("Makassar",   -5.15, 119.43, "Sulawesi"),
    ("Manado",      1.47, 124.84, "Sulawesi"),
    ("Miangas",     5.56, 126.58, "Sulawesi"),
    ("Ambon",      -3.70, 128.18, "Maluku"),
    ("Ternate",     0.79, 127.38, "Maluku"),
    ("Sorong",     -0.88, 131.26, "Papua"),
    ("Jayapura",   -2.53, 140.72, "Papua"),
    ("Merauke",    -8.49, 140.40, "Papua"),
]

# Indonesian national service box (land + approximate EEZ envelope)
BOX_LON = (94.0, 142.0)
BOX_LAT = (-12.0, 7.0)

GEO_SLOTS = {"113E": 113.0, "146E": 146.0}


def geo_elevation(lat, lon, slot_lon):
    """Elevation angle (deg) and slant range (km) from an earth station to a GEO satellite."""
    phi = np.radians(lat)
    dl = np.radians(slot_lon - lon)
    cg = np.cos(phi) * np.cos(dl)            # cosine of central angle
    r = RE + H_GEO
    d = np.sqrt(RE**2 + r**2 - 2 * RE * r * cg)
    el = np.degrees(np.arctan2(cg - RE / r, np.sqrt(1 - cg**2)))
    return el, d


def slant_range(h, el_deg):
    """Slant range (km) to a satellite at altitude h seen at elevation el."""
    e = np.radians(el_deg)
    return np.sqrt((RE + h)**2 - (RE * np.cos(e))**2) - RE * np.sin(e)


def central_angle(h, el_deg):
    """Earth central angle (deg) of the coverage circle for minimum elevation el."""
    e = np.radians(el_deg)
    return np.degrees(np.arccos(RE * np.cos(e) / (RE + h)) - e)


def bentpipe_rtt_ms(d_user, d_gw):
    """Two-way propagation delay (ms) for a transparent user->sat->gateway path."""
    return 2 * (d_user + d_gw) / C_KMS * 1e3


def orbital_period_min(h):
    return 2 * np.pi * np.sqrt((RE + h)**3 / MU) / 60
