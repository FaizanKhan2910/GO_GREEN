(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  if (root) root.PrisehatLocation = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  function isOutsideMumbai(latitude, longitude) {
    return !Number.isFinite(latitude) || !Number.isFinite(longitude) ||
      latitude < 18.85 || latitude > 19.35 || longitude < 72.75 || longitude > 73.05;
  }

  function pointInRing(point, ring) {
    let inside = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const xi = ring[i][0], yi = ring[i][1];
      const xj = ring[j][0], yj = ring[j][1];
      const intersect = ((yi > point[1]) !== (yj > point[1])) &&
        (point[0] < (xj - xi) * (point[1] - yi) / ((yj - yi) || 1e-12) + xi);
      if (intersect) inside = !inside;
    }
    return inside;
  }

  function requestLocation(navigatorLike, onSuccess, onError) {
    if (!navigatorLike.geolocation) {
      setTimeout(() => onError({ code: 2 }), 0);
      return;
    }
    navigatorLike.geolocation.getCurrentPosition(onSuccess, onError,
      { enableHighAccuracy: true, timeout: 10000, maximumAge: 0 });
  }

  function shouldRequestLocation(permissionState, userGesture) {
    return permissionState === 'granted' || (permissionState === 'prompt' && userGesture);
  }

  function locationSource({ manual, gpsMatch, exifMatch }) {
    if (manual) return 'manual';
    if (gpsMatch) return 'gps';
    if (exifMatch) return 'exif';
    return 'manual';
  }

  function gpsStatus(accuracy) {
    const rounded = Number.isFinite(accuracy) ? Math.round(accuracy) : null;
    if (rounded != null && rounded > 100) return `Low accuracy (±${rounded} m)`;
    return rounded != null ? `Location set (GPS, ±${rounded} m)` : 'Location set (GPS)';
  }

  return {
    isOutsideMumbai, pointInRing, requestLocation, shouldRequestLocation, locationSource, gpsStatus
  };
});
