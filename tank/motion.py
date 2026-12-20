"""Post-match evidence, never provided to a policy."""

from math import hypot


def dodges(frames, window=90):
    """Count each enemy shell once if it crosses a position vacated since launch.

    Use only recorded shell centres and past player positions since launch.
    The tank must survive that frame and have moved by at least one radius.
    The result is conservative because it excludes impacts between ticks.
    """
    events = []
    counted = set()
    for t, frame in enumerate(frames):
        if frame["outcome"] in (2, 3):
            continue
        ax, ay = frame["actors"][0][:2]
        for x, y, life, owner in frame["shells"]:
            launch = t + int(life) - 90
            if owner != 1 or launch in counted:
                continue
            for k in range(max(0, launch, t - window), t):
                ox, oy = frames[k]["actors"][0][:2]
                if hypot(x - ox, y - oy) <= 11 and hypot(ax - ox, ay - oy) >= 11:
                    events.append(t)
                    counted.add(launch)
                    break
    return events
