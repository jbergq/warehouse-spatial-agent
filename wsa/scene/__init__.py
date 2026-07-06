"""Scene API: a fluent spatial-reasoning library over a 3-D warehouse world model.

Public surface (import these): Scene + the value/selection types it returns. Internal engine
(costmap/structure/planner/picking) and grounding (render/viewsearch/egoview) live alongside but
are reached through the Scene API. Sits on the shared base at `wsa/` (config/structs/geometry/cache/dataset).
"""
from wsa.scene.scene import Selection, Entity, Region, Stack, Route
from wsa.scene.warehouse import WarehouseScene as Scene, Pallet
from wsa.scene.field import Field
from wsa.scene.graph import Graph
from wsa.scene.lane import Lane
from wsa.scene.planroutes import PlanRoutes, RouteLeg
from wsa.scene.view import View
from wsa.scene.world import World

__all__ = [
    "Scene", "Selection", "Entity", "Pallet", "Region", "Stack", "Route",
    "Field", "Graph", "Lane", "PlanRoutes", "RouteLeg", "View", "World",
]
