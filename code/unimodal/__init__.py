"""The Single-Peak Law: the layers of trained transformers go forward along one common way, and the separability of any two classes has one peak on it.

universal.py      the common way, the places of the layers and the levels of the networks (Section 3, 4.3, Appendix C)
waypoint.py       the waypoint law: two straight lines through one state that is common to all transformers (Section 6.3, Appendix K)
ratio.py          the unimodality ratio rho (Section 3, Appendix B)
reach.py          the layers between which the score of a task is highest (Theorem 1, Section 5)
separability.py   d' of all pairs of classes in one layer (Section 3, Appendix A)
cues.py           colour, texture, layout and outline of an image, computed from its pixels (Appendix D)
names.py          the public networks and the tasks (Appendix D, E, F and H)
networks.py       the features of the layers of a public network (Appendix E)
regions.py        d' of small regions (Section 4.7, Appendix F)
detection.py      a detector on the tokens of one layer (Section 5.3, Appendix G)
reason.py         why the way is common: the straight line, the way between two ends, directions (Section 6, Appendix J.2 and L)
eye.py            responses of fixed filters to an image, for the two ends of the way (Section 6.4, Appendix L)
questions.py      ResNet-18, and the questions that it is asked (Section 6.4, Appendix M)
models.py         the 12-block networks that are trained here (Section 7, Appendix N)
tasks.py          the object task and the colour task (Section 7, Appendix N)
stopping.py       the layer for a new task: where the search can stop (Section 9, Appendix R)"""
