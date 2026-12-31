"""The Single-Peak Law: the ability of a trained image transformer to tell two classes apart is highest once along the layers, and it hardly comes back after a fall.

separability.py   d' of all pairs of classes in one layer (Section 3.1, Appendix A)
ratio.py          rho, the share of the change that one peak explains (Section 3.1, Appendix B)
between.py        why there is one peak: the formula for the layers in between, a sum of two movements, and the number of turns (Section 4, Appendix H)
reason.py         the places of the layers before and after one more task is learned (Section 4.3, Appendix K)
stopping.py       the use: the layer for a new task, and where the search can stop (Section 5, Appendix N)
reach.py          the layers between which the score of a task is highest (Theorem 2, Section 5.1)
universal.py      the method with a common way, with which the formula is compared (Appendix L)
cues.py           colour, texture, layout and outline of an image, computed from its pixels (Appendix C)
names.py          the public networks and the tasks (Appendix C, D, E and F)
networks.py       the features of the layers of a public network (Appendix D)
regions.py        d' of small regions (Section 3.4, Appendix E)
detection.py      a detector on the tokens of one layer (Section 5.1, Appendix M.2)
models.py         the 12-block networks that are trained here (Appendix O.2 and P)
tasks.py          the object task and the colour task (Appendix K, O.2 and P)
feed.py           the images for the training"""
