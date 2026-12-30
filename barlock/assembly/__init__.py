"""Frame-exact master, broadcast title cards, and vertical reel assembly."""
from barlock.assembly.master import assemble_project_deliverables, detect_face_horizontal_center
from barlock.assembly.title_cards import (
    TitleCardCorner,
    TitleCardSpec,
    TitleCardStyle,
    build_broadcast_title_overlay,
    composite_title_card,
)

__all__ = [
    "assemble_project_deliverables",
    "detect_face_horizontal_center",
    "TitleCardCorner",
    "TitleCardSpec",
    "TitleCardStyle",
    "build_broadcast_title_overlay",
    "composite_title_card",
]
