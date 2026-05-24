# scripts/player.gd
# Player with boat pickup/placement + water restriction

extends CharacterBody2D

@export var speed: float = 280.0
@export var boat_speed: float = 420.0

var has_boat: bool = false
var current_boat: Node = null
var is_in_boat_mode: bool = false

@onready var world = get_parent()

func _ready() -> void:
	add_to_group("player")
	
	# Better player visual (small character with head + body)
	var img := Image.create(28, 32, false, Image.FORMAT_RGBA8)
	img.fill(Color(0, 0, 0, 0))
	
	# Body (green)
	for y in range(8, 32):
		for x in range(4, 24):
			img.set_pixel(x, y, Color(0.1, 0.7, 0.2))
	
	# Head (skin tone)
	for y in range(0, 10):
		for x in range(6, 22):
			img.set_pixel(x, y, Color(1.0, 0.85, 0.7))
	
	var tex := ImageTexture.create_from_image(img)
	$Sprite2D.texture = tex
	
	# Ensure proper collision layers
	collision_layer = 1
	collision_mask = 1

func _physics_process(_delta: float) -> void:
	var direction := Input.get_vector("ui_left", "ui_right", "ui_up", "ui_down")
	var current_speed := boat_speed if is_in_boat_mode else speed
	
	# Water restriction when in boat mode
	if is_in_boat_mode and world and world.has_method("get_biome_at"):
		var tile_x := int(global_position.x / 32.0)
		var tile_y := int(global_position.y / 32.0)
		var biome: int = world.get_biome_at(tile_x, tile_y)
		if biome != 0:  # Not water (ocean or river)
			direction = Vector2.ZERO
	
	velocity = direction * current_speed
	move_and_slide()
	
	# Interact with boat (E key)
	if Input.is_action_just_pressed("ui_accept"):  # E or Space
		_try_interact_with_boat()

func _try_interact_with_boat() -> void:
	if has_boat and current_boat:
		# Place boat on water
		if world and world.has_method("get_biome_at"):
			var tile_x := int(global_position.x / 32.0)
			var tile_y := int(global_position.y / 32.0)
			var biome: int = world.get_biome_at(tile_x, tile_y)
			if biome == 0:  # Water
				current_boat.place_down(global_position)
				is_in_boat_mode = true
				has_boat = false
				current_boat = null
				print("🚣 Boat placed - entering boat mode")
			else:
				print("Can't place boat on land")
		return
	
	# Try to pick up nearby boat
	var boats := get_tree().get_nodes_in_group("boat")
	for boat in boats:
		if boat is Area2D and global_position.distance_to(boat.global_position) < 60:
			if not boat.is_held_by_player:
				boat.pick_up(self)
				has_boat = true
				current_boat = boat
				is_in_boat_mode = false
				print("Picked up boat")
				return
