"""Bundle a local, dependency-free viewer with its completed image catalog."""
import argparse,json
from pathlib import Path

def build(output):
    catalog=json.loads((output/'results.json').read_text()) if (output/'results.json').exists() else []
    template=Path(__file__).with_name('highlight_a_viewer.html').read_text()
    encoded=json.dumps(catalog,ensure_ascii=False).replace('<','\\u003c')
    (output/'index.html').write_text(template.replace('__CATALOG__',encoded))
    print('Viewer catalog:',len(catalog),'images')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();build(args.output)
