from dataclasses import dataclass, field

@dataclass
class Position:
    x: float = 0.0
    y: float = 0.0

@dataclass
class State:
    position: Position = field(default_factory=Position)
    theta: float = 0.0

@dataclass
class CmdVel:
    linear_velocity: float = 0.0
    angular_velocity: float = 0.0

@dataclass
class Waypoint:
    waypoint_id : int = -1
    pose : State = field(default_factory=State)

@dataclass
class Edge:
    start_node_id : int = -1
    end_node_id : int = -1
    control1 : Position = field(default_factory=Position)
    control2 : Position = field(default_factory=Position)


