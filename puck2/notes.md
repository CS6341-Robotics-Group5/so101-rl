

- MJCF: xml description of the world
- model: what never changes (shapes, masses, joints)
- data: what changes (positions, velocities, time)


## modeling a rubber band
- model it with two springs from the side walls to a pocket that holds the puck
- like the real band, it is pre-stretched, so it is tight even at rest
- we can't measure the spring stiffness directly, so we choose the stiffness that best reproduces the measured shots (system identification)
- randomize stiffness during training