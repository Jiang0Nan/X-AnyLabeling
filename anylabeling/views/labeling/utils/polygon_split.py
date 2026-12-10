"""Validate a freehand cut without changing the source polygon."""

import math

from shapely.errors import GEOSException
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import linemerge, split, unary_union


def _valid_parts(polygon, pieces):
    if len(pieces) != 2 or any(
        part.geom_type != "Polygon"
        or not part.is_valid
        or part.area <= 0
        or len(part.interiors)
        for part in pieces
    ):
        return False
    tolerance = max(polygon.area, 1.0) * 1e-9
    return (
        pieces[0].intersection(pieces[1]).area <= tolerance
        and unary_union(pieces).symmetric_difference(polygon).area <= tolerance
    )


def _replace_seam(part, seam, simplified):
    """Splice one shared seam into a ring without recalculating intersections."""
    ring = list(part.exterior.coords)[:-1]
    replacement = list(simplified.coords)
    start = ring.index(replacement[0])
    end = ring.index(replacement[-1])
    # Both arcs include their endpoints. Exactly one follows the old seam;
    # the other is the original exterior and must stay byte-for-byte intact.
    forward = ring[start:end + 1] if start <= end else ring[start:] + ring[:end + 1]
    backward = ring[end:start + 1] if end <= start else ring[end:] + ring[:start + 1]
    if LineString(forward).equals(seam):
        return Polygon(replacement[:-1] + backward[:-1])
    if LineString(backward).equals(seam):
        return Polygon(forward[:-1] + list(reversed(replacement))[:-1])
    return part


def split_polygon(points, stroke, simplify_tolerance=0.0):
    """Return two exterior rings only for a complete, area-preserving cut.

    Coordinates stay in image space. The stroke is never extended or snapped,
    and invalid source polygons are never silently repaired.
    """
    if len(points) < 3 or len(stroke) < 2:
        return None
    if not all(math.isfinite(v) for xy in (*points, *stroke) for v in xy):
        return None
    try:
        polygon = Polygon(points)
        line = LineString(stroke)
        if (
            not polygon.is_valid
            or polygon.area <= 0
            or not line.is_simple
            or line.length == 0
            or polygon.contains(Point(stroke[0]))
            or polygon.contains(Point(stroke[-1]))
        ):
            return None
        pieces = list(split(polygon, line).geoms)
        if not _valid_parts(polygon, pieces):
            return None
        # Simplify the shared seam once and splice it into both result rings.
        # Re-splitting at rounded intersection coordinates can fail on slanted
        # outlines, silently leaving all original dense vertices in place.
        # Simplifying each result separately could create gaps or overlaps and
        # would also alter the source outline. Preserve a valid raw cut if the
        # simplified seam cannot partition this particular geometry safely.
        if simplify_tolerance > 0 and math.isfinite(simplify_tolerance):
            try:
                seam = pieces[0].boundary.intersection(pieces[1].boundary)
                if seam.geom_type == "MultiLineString":
                    seam = linemerge(seam)
                if seam.geom_type == "LineString":
                    simplified = seam.simplify(simplify_tolerance)
                    reduced = [
                        _replace_seam(part, seam, simplified) for part in pieces
                    ]
                    if _valid_parts(polygon, reduced):
                        pieces = reduced
            except (GEOSException, ValueError):
                pass
        return [list(part.exterior.coords)[:-1] for part in pieces]
    except (GEOSException, ValueError):
        return None
