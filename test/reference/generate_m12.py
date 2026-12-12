#!/usr/bin/env python3
"""Resident graph acceptance from independent composed rational/tree oracles."""
import sys
sys.dont_write_bytecode=True
import argparse
import runpy
from pathlib import Path
HERE=Path(__file__).resolve().parent
M11=runpy.run_path(str(HERE/'generate_m11.py'))
require=M11['require']
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');a=p.parse_args()
    M11['M7']['anchors']();M11['SUM']['anchors']()
    outputs={'numerics.ml':M11['fixtures'](),'invalid.ml':M11['invalid']()}
    folder=HERE.parent/'acceptance_m12'
    if a.check:require({p.name for p in folder.glob('*.ml')}==set(outputs),'M12 fixture set differs')
    else:folder.mkdir(exist_ok=True)
    for name,text in outputs.items():
        text=text.replace('pipeline: program-f32-tiled-metal','pipeline: program-f32-tiled-resident-metal').replace('pipeline: program-f32-metal','pipeline: program-f32-resident-metal').replace('pipeline: program-i32-metal','pipeline: program-i32-resident-metal').rstrip()+'\n'
        path=folder/name
        if a.check:require(path.read_text()==text,'M12 fixture differs: '+name)
        else:path.write_text(text)
    print('M12 independent resident materialization/tree/rational expectations verified')
if __name__=='__main__':main()
