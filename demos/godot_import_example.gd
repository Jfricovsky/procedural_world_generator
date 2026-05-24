"""
Godot 4 GDScript Example — Load Procedural World JSON
Attach to a TileMap node. Assumes you have:
- A TileSet with 7 tiles (IDs 0-6 matching biome IDs)
- Optional: ResourceNode.tscn and POINode.tscn scenes
"""

extends TileMap

@export var world_json_path: String = "res://data/world_data.json"
@export var resource_scene: PackedScene
@export var poi_scene: PackedScene

func _ready() -> void:
    if not FileAccess.file_exists(world_json_path):
        push_error("World JSON not found: " + world_json_path)
        return
    
    var file = FileAccess.open(world_json_path, FileAccess.READ)
    var json_string = file.get_as_text()
    var data = JSON.parse_string(json_string)
    
    if data == null:
        push_error("Failed to parse world JSON")
        return
    
    # Clear existing tiles
    clear()
    
    # Load tilemap
    var tilemap_data = data.get("tilemap", [])
    for y in range(data.height):
        for x in range(data.width):
            var biome_id = tilemap_data[y][x]
            # Assumes your TileSet has source_id 0 and atlas coords matching biome_id
            set_cell(0, Vector2i(x, y), 0, Vector2i(biome_id, 0))
    
    print("✅ Procedural world loaded: ", data.metadata)
    
    # Spawn resources
    if resource_scene and data.has("resources"):
        for res in data.resources:
            var node = resource_scene.instantiate()
            node.position = Vector2(res.pos[0] * 32 + 16, res.pos[1] * 32 + 16)  # assuming 32x32 tiles
            node.set_meta("type", res.type)
            node.set_meta("amount", res.amount)
            add_child(node)
    
    # Spawn POIs
    if poi_scene and data.has("pois"):
        for poi in data.pois:
            var node = poi_scene.instantiate()
            node.position = Vector2(poi.pos[0] * 32 + 16, poi.pos[1] * 32 + 16)
            node.set_meta("type", poi.type)
            node.set_meta("score", poi.score)
            add_child(node)
    
    print("🌍 World ready for play!")
