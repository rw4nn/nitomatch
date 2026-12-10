"""One package per sport.

A package here is one of two things: a profile of the shared engine (`beach_tennis`: a court,
a ball, a rally rule, a score, and nothing that draws or tracks) or an engine of its own
(`football`, which brought its own pipeline, app and routes). `nitomatch/core` holds what
every sport shares.

A profile registers itself in `nitomatch.core.sport` when its package is imported, which is
what makes `sports.sport("beach_tennis")` resolve without anyone importing the package first.
"""
