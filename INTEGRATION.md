# Prisehat Pulse Integration

All API calls use `POST /api/v1/analyses` with `X-API-Key` and multipart file fields.

## curl

```bash
curl -X POST http://localhost:8000/api/v1/analyses \
  -H 'X-API-Key: change-me' \
  -F 'image=@street.jpg' -F 'external_ref=FM-12345' \
  -F 'latitude=19.07' -F 'longitude=72.87' -F 'ward=K-East'
```

## Python

```python
import requests
with open('street.jpg', 'rb') as image:
    response = requests.post('http://localhost:8000/api/v1/analyses',
        headers={'X-API-Key': 'change-me'},
        files={'image': image},
        data={'external_ref': 'FM-12345', 'latitude': 19.07, 'longitude': 72.87})
print(response.json())
```

## JavaScript

```javascript
const form = new FormData();
form.set('image', file);
form.set('external_ref', 'FM-12345');
const response = await fetch('/api/v1/analyses', {
  method: 'POST', headers: {'X-API-Key': apiKey}, body: form
});
const result = await response.json();
```

Show `result.urls.overlay` in the complaint page and link `result.urls.report` as Download PDF. Embed the web UI with `<iframe src="https://host/" ...></iframe>`.

## Response and errors

Success is HTTP 201. Errors use `{"error":{"code":"...","message":"...","request_id":"uuid"}}`. Codes include `UNSUPPORTED_FORMAT`, `FILE_TOO_LARGE`, `CORRUPT_IMAGE`, `IMAGE_TOO_SMALL`, `GRAYSCALE_IMAGE`, `BAND_MISSING`, `NO_VALID_PIXELS`, `INVALID_COORDINATES`, `NOT_FOUND`, `UNAUTHORIZED`, and `INTERNAL`.

## Site aggregation

```bash
curl -X POST http://localhost:8000/api/v1/sites -H 'X-API-Key: change-me' -H 'Content-Type: application/json' -d '{"analysis_ids":["uuid-1","uuid-2"]}'
```

## Go-live checklist

- Confirm API keys and rotate secrets
- Set `PUBLIC_BASE_URL`, CORS origins and storage backend
- Provision TLS and trusted reverse proxy
- Confirm logo, report wording and legal retention policy
- Back up the storage volume
- Run `make verify` and the Docker smoke flow
