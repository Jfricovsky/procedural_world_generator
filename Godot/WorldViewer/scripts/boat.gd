# scripts/boat.gd
# Tiny boat that player can pick up and use on water

extends Area2D

var is_held_by_player: bool = false
var player_ref: Node = null

func _ready() -> void:
	# Simple blue boat sprite
	var img := Image.create(32, 20, false, Image.FORMAT_RGB8)
	img.fill(Color(0.2, 0.5, 0.9))
	var tex := ImageTexture.create_from_image(img)
	$Sprite2D.texture = tex
	
	body_entered.connect(_on_body_entered)

func _on_body_entered(body: Node2D) -> void:
	if body.is_in_group("player") and not is_held_by_player:
		$Label.visible = true

func _process(_delta: float) -> void:
	if is_held_by_player and player_ref:
		global_position = player_ref.global_position + Vector2(0, -20)
		$Label.visible = false

func pick_up(player: Node2D) -> void:
	is_held_by_player = true
	player_ref = player
	$Label.visible = false
	# Disable collision while held
	$CollisionShape2D.disabled = true

func place_down(pos: Vector2) -> void:
	is_held_by_player = false
	player_ref = null
	global_position = pos
	$CollisionShape2D.disabled = false
	$Label.visible = true
