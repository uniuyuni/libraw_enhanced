"""Read explicitly selected entries from the Cambridge SI-HDR ZIP using bounded Range requests."""
from pathlib import Path
import io, json, os, sys, urllib.request, zipfile

URL='https://api.repository.cam.ac.uk/server/api/core/bitstreams/3317aac1-0d53-4f07-a59d-34411e6210e0/content'
SIZE=21464539767
BUDGET=75_000_000


class Archive(io.RawIOBase):
    def __init__(self):
        self.position=0
        self.received=0
        self.first=0
        self.data=b''

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self,offset,whence=os.SEEK_SET):
        base={os.SEEK_SET:0,os.SEEK_CUR:self.position,os.SEEK_END:SIZE}[whence]
        self.position=base+offset
        if self.position<0:
            raise ValueError('negative offset')
        return self.position

    def read(self,n=-1):
        left=self.position
        n=min(n,SIZE-left) if n>=0 else SIZE-left
        if n<=0:
            return b''
        right=left+n
        if left<self.first or right>self.first+len(self.data):
            stop=min(SIZE,left+max(n,4_194_304))
            if self.received+stop-left>BUDGET:
                raise ValueError('download cap exceeded')
            headers={'Range':f'bytes={left}-{stop-1}','Accept-Encoding':'identity'}
            request=urllib.request.Request(URL,headers=headers)
            with urllib.request.urlopen(request,timeout=20) as f:
                expected=f'bytes {left}-{stop-1}/{SIZE}'
                if f.status!=206 or f.headers.get('Content-Range')!=expected:
                    raise OSError('server did not return the requested partial content')
                self.data=f.read(stop-left)
            if len(self.data)!=stop-left:
                raise OSError('short response')
            self.received+=len(self.data)
            self.first=left
        self.position=right
        return self.data[left-self.first:right-self.first]


if __name__=='__main__':
    source=Archive()
    with zipfile.ZipFile(source) as z:
        if len(sys.argv)==1:
            rows=[(i.filename,i.file_size) for i in z.infolist() if not i.is_dir()]
            print(json.dumps(rows,indent=2))
        else:
            folder=Path(sys.argv[1])
            for name in sys.argv[2:]:
                dest=folder/Path(name).name
                if dest.exists():
                    raise FileExistsError(dest)
                data=z.read(name)
                with dest.open('xb') as out:
                    out.write(data)
            print(f'transferred {source.received} bytes in partial content')
