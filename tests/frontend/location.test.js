const assert = require('node:assert/strict');
const location = require('../../src/prisehat_green/web/location-utils.js');

function mockGeolocation(positionError, position) {
  return { geolocation: { getCurrentPosition(success, error, options) {
    assert.equal(options.enableHighAccuracy, true);
    assert.equal(options.timeout, 10000);
    assert.equal(options.maximumAge, 0);
    if (positionError) error(positionError); else success(position);
  } } };
}

let success = null;
location.requestLocation(mockGeolocation(null, { coords: { latitude: 19.076, longitude: 72.8777, accuracy: 25 } }),
  (position) => { success = position; }, () => assert.fail('unexpected error'));
assert.equal(success.coords.accuracy, 25);
location.requestLocation(mockGeolocation({ code: 1 }), () => assert.fail('unexpected success'),
  (error) => assert.equal(error.code, 1));
location.requestLocation(mockGeolocation({ code: 2 }), () => assert.fail('unexpected success'),
  (error) => assert.equal(error.code, 2));
location.requestLocation(mockGeolocation({ code: 3 }), () => assert.fail('unexpected success'),
  (error) => assert.equal(error.code, 3));
assert.equal(location.gpsStatus(150), 'Low accuracy (±150 m)');
assert.equal(location.gpsStatus(25), 'Location set (GPS, ±25 m)');
assert.equal(location.shouldRequestLocation('granted', false), true);
assert.equal(location.shouldRequestLocation('prompt', false), false);
assert.equal(location.shouldRequestLocation('prompt', true), true);
assert.equal(location.shouldRequestLocation('denied', true), false);
assert.equal(location.locationSource({ manual: true, gpsMatch: true, exifMatch: true }), 'manual');
assert.equal(location.locationSource({ manual: false, gpsMatch: true, exifMatch: true }), 'gps');
assert.equal(location.locationSource({ manual: false, gpsMatch: false, exifMatch: true }), 'exif');
assert.equal(location.isOutsideMumbai(19.07, 72.87), false);
assert.equal(location.isOutsideMumbai(18.0, 72.0), true);
const ring = [[72.810,18.890],[72.840,18.890],[72.840,18.945],[72.810,18.945],[72.810,18.890]];
assert.equal(location.pointInRing([72.825,18.9175], ring), true);
assert.equal(location.pointInRing([72.70,18.70], ring), false);
location.requestLocation({}, () => assert.fail('unexpected success'), (error) => {
  assert.equal(error.code, 2);
  console.log('location unit scenarios passed');
});
