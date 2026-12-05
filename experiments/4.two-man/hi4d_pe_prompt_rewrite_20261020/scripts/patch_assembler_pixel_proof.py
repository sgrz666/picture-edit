#!/usr/bin/env python3
"""Close the loop the declaration cannot close by itself.

The assembler writes `person_order.slot0_identity` *and* renders the guides, so if the
identity -> native-slot map ({'A':0,'B':1}) were wrong the text/image gate would still
trust the wrong declaration: both sides of that comparison come from the same line of code.

This proves the map against pixels. For each isolated guide, the ink centroid of the image
actually fed to the generator must be nearer to the declared identity's own keypoints than to
the other identity's. No distance threshold is invented -- it is a relative nearest-neighbour
test, skipped only for pairs whose two people sit so close in target space that the pixels
carry no information either way (that rate is measured offline by the audit gate, not here).
"""

from pathlib import Path
import sys

TARGET = Path('/home/shangguanrz/project/pic-edit/scripts/data/assemble_qwen21_fixedpair_v5.py')

OLD = ("            roles+=['combined_pose','person_0_pose','person_1_pose']\n"
       "            problems=person_order.verify_condition(case['prompt'],order)\n")
NEW = (
    "            roles+=['combined_pose','person_0_pose','person_1_pose']\n"
    "            # The declaration and the pixels come from the same code, so prove the\n"
    "            # identity->slot map against the rendered image itself: the ink centroid of\n"
    "            # the guide fed to the generator must sit nearer its own person than the other.\n"
    "            from PIL import Image\n"
    "            centre={}\n"
    "            for key in ('A','B'):\n"
    "                pts=points[slot_of[key]]\n"
    "                pts=pts[np.isfinite(pts).all(axis=1)]\n"
    "                centre[key]=((float(pts[:,0].mean()),float(pts[:,1].mean()))\n"
    "                              if len(pts) else None)\n"
    "            if centre['A'] is None or centre['B'] is None:\n"
    "                raise ValueError('Hi4D '+row['pair_id']+' has no usable target keypoints for '\n"
    "                    'one identity, so the guide pixels cannot be attributed at all')\n"
    "            if max(abs(centre['A'][0]-centre['B'][0]),\n"
    "                   abs(centre['A'][1]-centre['B'][1]))>=person_order.MIN_RESOLVABLE_GAP_PX:\n"
    "                for slot_name,identity in (('person_0',order['slot0_identity']),\n"
    "                                          ('person_1',order['slot1_identity'])):\n"
    "                    other='B' if identity=='A' else 'A'\n"
    "                    drawn=dest/(row['pair_id']+'_'+slot_name+'_pose.png')\n"
    "                    ink=np.array(Image.open(drawn).convert('RGB')).astype(np.int32)\n"
    "                    ys,xs=np.nonzero((ink.sum(axis=2)>60)&(ink.max(axis=2)>40))\n"
    "                    if xs.size==0:\n"
    "                        raise ValueError('Hi4D '+row['pair_id']+' '+slot_name+'_pose.png is '\n"
    "                            'blank; the generator would receive an empty skeleton')\n"
    "                    here=(float(xs.mean()),float(ys.mean()))\n"
    "                    d_same=float(np.hypot(here[0]-centre[identity][0],\n"
    "                                          here[1]-centre[identity][1]))\n"
    "                    d_other=float(np.hypot(here[0]-centre[other][0],\n"
    "                                          here[1]-centre[other][1]))\n"
    "                    if d_same>=d_other:\n"
    "                        raise ValueError('Hi4D '+row['pair_id']+' '+slot_name+'_pose pixels '\n"
    "                            'belong to identity '+other+' but the record declares '+identity+\n"
    "                            ' -- the identity->slot map is wrong (distance to declared '\n"
    "                            +str(round(d_same,1))+', to the other '+str(round(d_other,1))+')')\n"
    "            problems=person_order.verify_condition(case['prompt'],order)\n")


def main():
    text = TARGET.read_text(encoding='utf-8')
    if 'the identity->slot map is wrong' in text:
        print('already patched')
        return 0
    if text.count(OLD) != 1:
        print(f'ANCHOR COUNT {text.count(OLD)} -- refusing to write')
        return 1
    before = text
    after = text.replace(OLD, NEW)
    TARGET.write_text(after, encoding='utf-8')
    print('patched', TARGET, f'(+{len(after.splitlines())-len(before.splitlines())} lines)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
