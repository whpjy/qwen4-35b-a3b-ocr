"""Request-only image encoding. Original assets are never modified."""
import base64
import hashlib
import io
import json
from pathlib import Path

from PIL import Image, ImageOps

PREFIX = 'data:image/jpeg;base64,'


def encode_image(path: Path, *, max_side=2560, quality=85, max_uri_bytes=8*1024*1024,
                 cache_dir=None, context=None):
    raw = path.read_bytes()
    identity = {'version': 1, 'sha256': hashlib.sha256(raw).hexdigest(),
                'region': context or {}, 'max_side': max_side, 'quality': quality,
                'max_uri_bytes': max_uri_bytes, 'format': 'JPEG'}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    target = Path(cache_dir)/f'{key}.jpg' if cache_dir else None
    metadata = target.with_suffix('.json') if target else None
    if target and target.is_file() and metadata.is_file():
        encoded = target.read_bytes()
        info = json.loads(metadata.read_text(encoding='utf-8'))
        if (info.get('encoded_sha256') == hashlib.sha256(encoded).hexdigest()
                and len(PREFIX) + 4*((len(encoded)+2)//3) <= max_uri_bytes):
            return PREFIX+base64.b64encode(encoded).decode('ascii'), {**info, 'cached': True}
    with Image.open(io.BytesIO(raw)) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
        original_size = image.size
        side = max_side
        for _ in range(24):
            resized = image.copy()
            resized.thumbnail((side, side), Image.Resampling.LANCZOS)
            output = io.BytesIO()
            resized.save(output, format='JPEG', quality=quality, optimize=True)
            encoded = output.getvalue()
            uri_size = len(PREFIX) + 4*((len(encoded)+2)//3)
            if uri_size <= max_uri_bytes:
                break
            if quality > 55:
                quality = max(55, quality-10)
            else:
                side = max(1, int(side*.8))
        else:
            raise ValueError('image_payload_too_large: cannot satisfy local Data URI limit')
    info = {**identity, 'original_bytes': len(raw), 'original_size': original_size,
            'encoded_bytes': len(encoded), 'data_uri_bytes': uri_size,
            'encoded_size': resized.size, 'encoded_quality': quality,
            'encoded_sha256': hashlib.sha256(encoded).hexdigest(), 'cached': False}
    if target:
        target.parent.mkdir(parents=True, exist_ok=True)
        # Atomic, unique temp paths also permit concurrent readers of the cache.
        import uuid
        for dest, data in [(target, encoded), (metadata, json.dumps(info).encode('utf-8'))]:
            # Keep the temporary name shorter than the 64-character cache key.
            # Appending a UUID to that key exceeded Windows MAX_PATH after the
            # module was moved into a deeper repository directory.
            temp = dest.with_name(uuid.uuid4().hex+'.tmp')
            try:
                temp.write_bytes(data)
                temp.replace(dest)
            finally:
                temp.unlink(missing_ok=True)
    return PREFIX+base64.b64encode(encoded).decode('ascii'), info


class ModelHTTPError(RuntimeError):
    def __init__(self, status, body):
        self.status = status
        self.body = body
        super().__init__(f'HTTP {status}: {body[:500]}')

    @property
    def image_too_large(self):
        text = self.body.lower()
        return (self.status in {400, 413} and any(s in text for s in (
            'max bytes per data-uri', 'image_payload_too_large', 'image size exceeds',
            'image too large', 'request entity too large', 'payload too large',
            'getmaxstringlength()',
        )))
