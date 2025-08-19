import asyncio
import json
import websockets
from flask import Flask, request, jsonify
import threading

app = Flask(__name__)

@app.after_request
def add_cors_headers(resp):
    resp.headers['Access-Control-Allow-Origin'] = '*'
    resp.headers['Access-Control-Allow-Methods'] = 'GET,POST,OPTIONS'
    resp.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    return resp

connected = set()
async_loop = None
collision_count = 0
latest_captured_image = None
latest_robot_position = None
goal_was_reached = False

FLOOR_HALF = 50

def corner_to_coords(corner: str, margin=5):
    c = (corner or "").upper()
    x = FLOOR_HALF - margin if "E" in c else -(FLOOR_HALF - margin)
    z = FLOOR_HALF - margin if "S" in c else -(FLOOR_HALF - margin)
    if c in ("NE","EN","TR"): x, z = (FLOOR_HALF - margin, -(FLOOR_HALF - margin))
    if c in ("NW","WN","TL"): x, z = (-(FLOOR_HALF - margin), -(FLOOR_HALF - margin))
    if c in ("SE","ES","BR"): x, z = (FLOOR_HALF - margin, (FLOOR_HALF - margin))
    if c in ("SW","WS","BL"): x, z = (-(FLOOR_HALF - margin), (FLOOR_HALF - margin))
    return {"x": x, "y": 0, "z": z}

async def ws_handler(websocket, path=None):
    global collision_count, latest_captured_image, latest_robot_position, goal_was_reached
    connected.add(websocket)
    print("Client connected via WebSocket")
    try:
        async for message in websocket:
            try:
                data = json.loads(message)
                if isinstance(data, dict):
                    t = data.get("type")
                    if t == "collision":
                        collision_count += 1
                    elif t == "capture_image_response":
                        latest_captured_image = data.get("image")
                        latest_robot_position = data.get("position")
                    elif t == "goal_reached":
                        goal_was_reached = True
            except Exception:
                pass
    finally:
        connected.discard(websocket)
        print("Client disconnected")

def broadcast(msg: dict):
    if not connected: return False
    for ws in list(connected):
        try:
            asyncio.run_coroutine_threadsafe(ws.send(json.dumps(msg)), async_loop)
        except Exception:
            pass
    return True

@app.route('/move_rel', methods=['POST'])
def move_rel():
    payload = request.get_json() or {}
    broadcast(payload if payload.get("command") else {**payload, "command":"move_relative"})
    return jsonify({'status': 'ok'})

# Optional absolute move (target x,z)
@app.route('/move', methods=['POST'])
def move_abs():
    data = request.get_json() or {}
    broadcast({ "command": "move", "target": {"x": data.get("x",0), "y": 0, "z": data.get("z",0)} })
    return jsonify({'status': 'ok', 'target': {"x": data.get("x",0), "y": 0, "z": data.get("z",0)}})

@app.route('/stop', methods=['POST'])
def stop():
    broadcast({ "command": "stop" })
    return jsonify({'status': 'ok'})

@app.route('/capture', methods=['POST'])
def capture():
    broadcast({"command": "capture_image"})
    return jsonify({'status': 'ok'})

@app.route('/goal', methods=['POST'])
def set_goal():
    data = request.get_json() or {}
    pos = corner_to_coords(data['corner']) if 'corner' in data else {
        "x": float(data.get("x", 0)), "y": float(data.get("y", 0)), "z": float(data.get("z", 0))
    }
    broadcast({"command": "set_goal", "position": pos})
    return jsonify({'status': 'goal set', 'goal': pos})

@app.route('/obstacles/motion', methods=['POST'])
def set_obstacle_motion():
    cfg = request.get_json() or {}
    cfg.setdefault("command", "set_obstacle_motion")
    broadcast(cfg)
    return jsonify({'status': 'obstacle motion updated', 'config': cfg})

@app.route('/latest_image', methods=['GET'])
def get_latest_image():
    return jsonify({'image': latest_captured_image, 'position': latest_robot_position})

@app.route('/goal_status', methods=['GET'])
def get_goal_status():
    return jsonify({'goal_reached': goal_was_reached})

@app.route('/collisions', methods=['GET'])
def get_collisions():
    return jsonify({'count': collision_count})

@app.route('/reset', methods=['POST'])
def reset():
    global collision_count, latest_captured_image, latest_robot_position, goal_was_reached
    collision_count = 0
    latest_captured_image = None
    latest_robot_position = None
    goal_was_reached = False
    broadcast({"command": "reset"})
    return jsonify({'status': 'ok', 'collisions': 0})

def start_flask():
    app.run(port=5000)

async def main():
    global async_loop
    async_loop = asyncio.get_running_loop()
    await websockets.serve(ws_handler, "localhost", 8080)
    print("WebSocket server started on ws://localhost:8080")
    await asyncio.Future()  # Run forever

if __name__ == "__main__":
    threading.Thread(target=start_flask, daemon=True).start()
    asyncio.run(main())
