"""A Layer Is a Sample:  what a layer of a network sees, foretold by drawing features from other networks.

networks     the 36 public networks and how every block is read
cues         colour, texture, layout and outline of a picture (no network)
store        the features of all layers
measure      d' and right answers for groups of pictures, how alike two layers are, named properties
properties   named properties of the pictures of ADE20K
sample       a sample of p features at depth s:  from one network, or from many
score        how well the tables are foretold

The pictures are those of ADE20K.  With PICTURES=coco in the environment all scripts use the pictures of COCO instead (Appendix F.3).
"""

import os

PICTURES = os.environ.get("PICTURES", "ade")
