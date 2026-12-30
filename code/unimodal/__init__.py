"""The Single-Peak Law: along the layers of a trained transformer, the separability of any two classes rises once and falls once.

ratio.py          the unimodality ratio rho (Section 3, Appendix B)
separability.py   d' of all pairs of classes in one layer (Section 3, Appendix A)
cues.py           colour, texture, layout and outline of an image, computed from its pixels (Appendix C)
names.py          the public networks and the tasks (Appendix C and D)
networks.py       the features of the layers of a public network (Appendix D)
models.py         the 12-block networks that are trained here (Section 6, Appendix F)
tasks.py          the object task and the colour task (Section 6, Appendix F)
stopping.py       the layer for a new task: where the search can stop (Section 8, Appendix K)"""
