"""The Single-Peak Law: the layers of trained transformers go forward along one common way, and the separability of any two classes has one peak on it.

universal.py      the common way, the places of the layers and the levels of the networks (Section 3, 4.3, Appendix C)
ratio.py          the unimodality ratio rho (Section 3, Appendix B)
reach.py          the layers between which the score of a task is highest (Theorem 1, Section 5)
separability.py   d' of all pairs of classes in one layer (Section 3, Appendix A)
cues.py           colour, texture, layout and outline of an image, computed from its pixels (Appendix D)
names.py          the public networks and the tasks (Appendix D, E, F and H)
networks.py       the features of the layers of a public network (Appendix E)
regions.py        d' of small regions (Section 4.6, Appendix F)
models.py         the 12-block networks that are trained here (Section 7, Appendix K)
tasks.py          the object task and the colour task (Section 7, Appendix K)
stopping.py       the layer for a new task: where the search can stop (Section 9, Appendix P)"""
