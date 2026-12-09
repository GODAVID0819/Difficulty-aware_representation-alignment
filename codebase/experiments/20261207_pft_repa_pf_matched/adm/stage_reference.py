"""Read just the two FID statistics arrays from OpenAI's public ImageNet archive."""
import io
from pathlib import Path
import zipfile

import numpy as np
import requests

URL = "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz"


class RemoteFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.session = requests.Session()
        r = self.session.head(url, timeout=30)
        r.raise_for_status()
        self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.size][whence] + offset
        return self.pos

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.pos+n,self.size)
        if end <= self.pos:
            return b""
        r = self.session.get(self.url, headers={"Range":f"bytes={self.pos}-{end-1}"}, timeout=90)
        if r.status_code != 206 or len(r.content) != end-self.pos:
            raise OSError(f"Invalid range response {r.status_code}")
        self.pos = end
        return r.content


if __name__=="__main__":
    with zipfile.ZipFile(RemoteFile(URL)) as archive:
        mu, sigma = [np.load(io.BytesIO(archive.read(name+".npy"))) for name in ("mu","sigma")]
    assert mu.shape==(2048,) and sigma.shape==(2048,2048)
    dest = Path(__file__).parent/"reference.npz"
    np.savez(dest.with_suffix(".partial.npz"),mu=mu,sigma=sigma)
    dest.with_suffix(".partial.npz").replace(dest)
