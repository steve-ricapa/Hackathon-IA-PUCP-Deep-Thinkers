"""Offline solar geometry (geometric center of sun, no refraction)."""
from datetime import datetime, timedelta, timezone

import numpy as np

LIMA = timezone(timedelta(hours=-5), 'America/Lima')  # fixed for the official 2024 period


def civil(t):
    x = datetime.fromisoformat(np.datetime_as_string(np.datetime64(t, 'm'), unit='m'))
    return x.replace(tzinfo=timezone.utc).astimezone(LIMA)


def solar(t, lat, lon):
    """Returns ENU unit vector, apparent solar hour, elevation and azimuth (degrees)."""
    t = np.atleast_1d(np.asarray(t, dtype='datetime64[m]'))
    lat, lon = np.broadcast_arrays(lat, lon)
    mins = t.astype('int64').reshape((-1,) + (1,) * lat.ndim)
    j = (2440587.5 + mins / 1440 - 2451545) / 36525
    deg = np.deg2rad
    l = deg((280.46646 + j * (36000.76983 + j * .0003032)) % 360)
    m = deg(357.52911 + j * (35999.05029 - .0001537 * j))
    e = .016708634 - j * (.000042037 + .0000001267 * j)
    center = deg((1.914602-j*(.004817+.000014*j))*np.sin(m) + (.019993-.000101*j)*np.sin(2*m) + .000289*np.sin(3*m))
    omega = deg(125.04-1934.136*j)
    eps = deg(23 + (26 + (21.448-j*(46.815+j*(.00059-j*.001813)))/60)/60+.00256*np.cos(omega))
    dec = np.arcsin(np.sin(eps)*np.sin(l+center-deg(.00569+.00478*np.sin(omega))))
    a = np.tan(eps/2)**2
    eq = 4*np.rad2deg(a*np.sin(2*l)-2*e*np.sin(m)+4*e*a*np.sin(m)*np.cos(2*l)-.5*a*a*np.sin(4*l)-1.25*e*e*np.sin(2*m))
    hour = ((mins % 1440 + eq + 4*lon) % 1440)/60
    h, p = deg(15*(hour-12)), deg(lat)
    east = -np.cos(dec)*np.sin(h)
    north = np.cos(p)*np.sin(dec)-np.sin(p)*np.cos(dec)*np.cos(h)
    up = np.sin(p)*np.sin(dec)+np.cos(p)*np.cos(dec)*np.cos(h)
    return np.stack((east,north,up),-1), hour, np.rad2deg(np.arcsin(np.clip(up,-1,1))), np.rad2deg(np.arctan2(east,north))%360


def intervals(hour, elevation):
    return dict(pre_dawn=(hour<12)&(elevation<0)&(elevation>=-25),
                morning=(hour<10.5)&(elevation>=0), noon=(hour>=10.5)&(hour<13.5)&(elevation>=0),
                afternoon=(hour>=13.5)&(elevation>=0), dusk=(hour>=12)&(elevation<0)&(elevation>=-25),
                night=elevation < -25)


def illumination(sun, gradient):
    n = np.concatenate((-gradient, np.ones_like(gradient[..., :1])), -1)
    return np.maximum(0, np.sum(n*sun, -1)/np.linalg.norm(n, axis=-1)) * (sun[..., 2]>0)
