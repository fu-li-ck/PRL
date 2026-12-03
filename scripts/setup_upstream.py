"""Fetch the upstream architecture implementations used in the experiments."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'SND': ('DZhaoXd/SND','9669d8c985c9364f37599266785545919d55bcb3'),
    'SFDA-CCRC': ('aoge1993/SFDA-CCRC','d40e88848d2a45b0bf133f119f105259cd64e23b'),
    'IRSTD-SFDA': ('hong-xu-king/IRSTD-SFDA','3c926fe3ea977c816ea388a8916a5fe1ec09cbe5'),
    'SFDA-CBMT': ('lloongx/SFDA-CBMT','e28f3f7ac48302e2d41082173f1a9ef1fecacf6e'),
    'BasicIRSTD': ('XinyiYing/BasicIRSTD','95650c3970da070473ae7cbd98d1d610aa69fd5b'),
    'MSHNet': ('ying-fu/MSHNet','46cdfd46802629da51f70124662af7335be74b56'),
    'SCTransNet': ('xdFai/SCTransNet','e0276283794e9a54db334c2105f6e70107312202'),
    'PIN-DGA': ('jzchenriver/PIN-DGA','19ee94767d1ee2576b72fea5ccead1596893762b'),
    'InfMAE': ('liufangcen/InfMAE','e3b2103f8ac59ea8c8cf69b75ecc8b7e3e14d3bb'),
}
def main():
    for name,(repo,commit) in SOURCES.items():
        path=ROOT/'third_party'/name
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            subprocess.run(['git','clone','https://github.com/'+repo+'.git',str(path)],check=True)
            subprocess.run(['git','-C',str(path),'checkout','--detach',commit],check=True)
        actual=subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
        if actual!=commit:
            raise RuntimeError(f'{name} requires {commit}, found {actual}')
    net=ROOT/'third_party/BasicIRSTD/net.py'
    lines=net.read_bytes().splitlines(keepends=True)
    changed=[l for l in lines if l.strip()!=b'from skimage.feature.tests.test_orb import img']
    if changed!=lines:
        net.write_bytes(b''.join(changed))
if __name__=='__main__':
    main()
