import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
from mpc_osqp.struct import State, Position, Waypoint, Edge, CmdVel
import json
import math
import osqp
import numpy as np
from scipy import sparse


ARRIVAL_DISTANCE_THRESHOLD = 0.05
ARRIVAL_ANGLE_THRESHOLD = math.pi / 90.0
P_GAIN = 0.5 * math.pi

N = 15
dt = 0.1

MPC_WEIGHT = 0.005
ANGLE_WEIGHT = 1.8
V_MIN = 0.0
V_MAX = 0.5
W_MIN = -2.0
W_MAX = 2.0


class AgentNode(Node):
    def __init__(self):
        super().__init__('mpc_node')

        self.waypoints = {}
        self.edges = {}

        self.declare_parameter('map_file_path','')
        map_file_path = self.get_parameter('map_file_path').get_parameter_value().string_value
        self.load_map_data(map_file_path)

        self.robot_pose = State()
        self.prev_velocity = CmdVel()

        self.prev_time = 0.0
        self.start_time = self.get_clock().now()

        self.current_waypoint_id = 0
        self.curr_edge = Edge()
        self.next_edge = Edge()

        self.reference = np.zeros((3 * N, 1))
        self.mpc_result = np.zeros((3 * N, 1))

        self.prob = None

        pose_timer_period = 0.05
        self.pose_timer = self.create_timer(pose_timer_period, self.pose_timer_callback)

        map_timer_period = 1.0
        self.map_timer = self.create_timer(map_timer_period, self.map_timer_callback)

        self.pose_visualizer = self.create_publisher(Marker, 'robot_pose', 10)
        self.trajectory_visualizer = self.create_publisher(MarkerArray, 'trajectory', 10)
        self.track_visualizer = self.create_publisher(MarkerArray, 'track', 10)

        
    def pose_timer_callback(self):
        self.update_pose()
        self.visualize_pose()
        self.visualize_trajectory()
    

    def map_timer_callback(self):
        self.visualize_track()


    def update_pose(self):
        now = self.get_clock().now()
        chrono_current_time = now.nanoseconds / 1e9
        current_time = chrono_current_time

        if self.prev_time == 0.0:
            self.prev_time = current_time
            return
        
        step_dt = current_time - self.prev_time

        cmd_vel = self.agent_controller()

        self.robot_pose.position.x += math.cos(self.robot_pose.theta) * cmd_vel.linear_velocity * step_dt
        self.robot_pose.position.y += math.sin(self.robot_pose.theta) * cmd_vel.linear_velocity * step_dt
        self.robot_pose.theta = self.normalize_angular(self.robot_pose.theta + cmd_vel.angular_velocity * step_dt)

        self.prev_time = current_time


    def agent_controller(self):
        cmd_vel = CmdVel()

        next_waypoint_id = (self.current_waypoint_id + 1) % len(self.waypoints)

        curr_waypoint = self.waypoints[self.current_waypoint_id]
        next_waypoint = self.waypoints[next_waypoint_id]

        self.curr_edge = self.edges[self.current_waypoint_id]
        self.next_edge = self.edges[next_waypoint_id]

        dist_to_goal = math.sqrt((next_waypoint.pose.position.x - self.robot_pose.position.x)**2 + (next_waypoint.pose.position.y - self.robot_pose.position.y)**2)

        if (dist_to_goal < ARRIVAL_DISTANCE_THRESHOLD):
            angle_diff = self.normalize_angular(next_waypoint.pose.theta - self.robot_pose.theta)

            self.prev_velocity = CmdVel(0.0, 0.0)

            if (abs(angle_diff) > ARRIVAL_ANGLE_THRESHOLD):
                cmd_vel.linear_velocity = 0.0;
                cmd_vel.angular_velocity = P_GAIN * angle_diff

                return cmd_vel
            
            self.current_waypoint_id = next_waypoint_id

        cmd_vel = self.mpc_calculator()

        self.get_logger().info(f'opt_vel: {cmd_vel.linear_velocity, cmd_vel.angular_velocity} ')

        self.prev_velocity = cmd_vel
        return cmd_vel


    def mpc_calculator(self):  
        v = self.prev_velocity.linear_velocity
        phi = self.robot_pose.theta

        self.get_logger().info(f'v, phi: {v, phi} ')

        A = np.array([
            [1.0, 0.0, 0.0],
            [-v*math.sin(phi)*dt, 1.0, 0.0],
            [v*math.cos(phi)*dt, 0.0, 1.0]
        ])       

        B = np.array([
            [0.0, dt],
            [math.cos(phi)*dt, 0.0],
            [math.sin(phi)*dt, 0.0]
        ])       

        C = np.eye(3)        

        q = np.array([
            [ANGLE_WEIGHT, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ])

        Q = np.kron(np.eye(N), q)

        d = np.eye(N) - np.eye(N, k=1)
        d[N-1, N-1] = 0.0
        D = np.kron(np.eye(2), d)

        G = np.zeros((N * C.shape[0], A.shape[1]))
        H = np.zeros((N * C.shape[0], N * B.shape[1]))
        F = np.zeros((N * C.shape[0], B.shape[1]))

        h_blocks = []

        curr_CA = C.copy() 

        for i in range(N):
            G[i*C.shape[0] : (i+1)*C.shape[0], : ] = curr_CA @ A
            F[i*C.shape[0] : (i+1)*C.shape[0], : ] = curr_CA @ B

            h_blocks.append(curr_CA @ B)

            curr_CA = curr_CA @ A

        for i in range(N):
            # for j in range(i+1):
            #     H[i*C.shape[0] : (i+1)*C.shape[0], j * B.shape[1] : (j+1) * B.shape[1]] = h_blocks[i - j]
            for j in range(i):
                H[i*C.shape[0] : (i+1)*C.shape[0], j * B.shape[1] : (j+1) * B.shape[1]] = h_blocks[i - j - 1]

        
        x0 = np.array([
            [self.robot_pose.theta],
            [self.robot_pose.position.x],
            [self.robot_pose.position.y]
        ])

        u0 = np.array([
            [self.prev_velocity.linear_velocity],
            [self.prev_velocity.angular_velocity]
        ])

        self.update_reference()

        P = H.T @ Q @ H + MPC_WEIGHT * D.T @ D
        P = 0.5 * (P + P.T)

        error = G @ x0 + F @ u0 - self.reference 
        # error = G @ x0 - self.reference      
        # for i in range(0, error.shape[0], 3):
        #     error[i] = math.atan2(math.sin(error[i]), math.cos(error[i]))
        theta_idx = np.arange(0, error.shape[0], 3)
        error[theta_idx] = np.arctan2(np.sin(error[theta_idx]), np.cos(error[theta_idx]))

        q = (H.T @ Q @ error).flatten()
        
        A_constraints = sparse.eye(N * u0.shape[0], format='csc')

        lower_boundary = np.zeros(N * u0.shape[0])
        upper_boundary = np.zeros(N * u0.shape[0])

        for i in range(N):
            lower_boundary[i*2 + 0] = V_MIN
            upper_boundary[i*2 + 0] = V_MAX
            lower_boundary[i*2 + 1] = W_MIN
            upper_boundary[i*2 + 1] = W_MAX
        
        P_sparse = sparse.csc_matrix(P)

        self.prob = osqp.OSQP()
        self.prob.setup(P_sparse, q, A_constraints, lower_boundary, upper_boundary, verbose= False)

        res = self.prob.solve()

        opt_vel = CmdVel()
        if res.info.status == 'solved':
            opt_vel.linear_velocity = res.x[0]
            opt_vel.angular_velocity = res.x[1]

            self.mpc_result = G @ x0.flatten() + H @ res.x + F @ u0.flatten()
            # self.mpc_result = G @ x0.flatten() + H @ res.x  
        else:
            opt_vel.linear_velocity = 0.0
            opt_vel.angular_velocity = 0.0

        return opt_vel


    def update_reference(self):
        closest_t = self.find_closest_t(self.robot_pose, self.curr_edge)
        position_t = Position()

        ref = np.zeros((N * 3, 1))

        for i in range(N):
            t_index = closest_t + i * 0.03  # 일단 이거 밀어봄

            if t_index < 1.0:
                position_t = self.find_position_t(t_index, self.curr_edge)
                position_t_plus = self.find_position_t(t_index+0.01, self.curr_edge)
                dx = position_t_plus.x - position_t.x
                dy = position_t_plus.y - position_t.y
                
            else:
                position_t = self.find_position_t(1.0, self.curr_edge)
                position_t_minus = self.find_position_t(0.99, self.curr_edge)
                dx = position_t.x - position_t_minus.x 
                dy = position_t.y - position_t_minus.y 
                # if (self.next_edge.control1 == self.next_edge.control2):
                #     position_t = self.find_position_t(0.99, self.curr_edge)
                #     position_t_plus = self.find_position_t(1.0, self.curr_edge)

                # else:
                #     position_t = self.find_position_t(t_index-1.0, self.next_edge)
                #     position_t_plus = self.find_position_t(t_index-0.99, self.next_edge)

            theta = math.atan2(dy, dx)

            r0 = np.array([
                [self.normalize_angular(theta)],
                [position_t.x],
                [position_t.y]
            ])

            ref[i * 3 : (i+1) * 3, : ] = r0

        self.reference = ref


    def find_closest_t(self, pose : State, edge : Edge):
        min_dist = float('inf') 
        best_t = 0.0
        steps = 33

        start_node = self.waypoints.get(int(edge.start_node_id))
        end_node = self.waypoints.get(int(edge.end_node_id))

        p0 = start_node.pose.position
        p1 = edge.control1
        p2 = edge.control2
        p3 = end_node.pose.position

        for i in range(steps + 1):
            t = i / float(steps)
            
            pt = self.find_position_t(t, edge)
            
            dx = pose.position.x - pt.x
            dy = pose.position.y - pt.y
            dist = dx*dx + dy*dy

            if dist < min_dist:
                min_dist = dist
                best_t = t

        return min(best_t, 0.99)

    
    def find_position_t(self, t, edge : Edge):
        start_node = self.waypoints.get(int(edge.start_node_id))
        end_node = self.waypoints.get(int(edge.end_node_id))

        p0 = start_node.pose.position
        p1 = edge.control1
        p2 = edge.control2
        p3 = end_node.pose.position

        x = ((1-t)**3 * p0.x) + (3 * (1-t)**2 * t * p1.x) + (3 * (1-t) * t**2 * p2.x) + (t**3 * p3.x)
        y = ((1-t)**3 * p0.y) + (3 * (1-t)**2 * t * p1.y) + (3 * (1-t) * t**2 * p2.y) + (t**3 * p3.y)

        position_t = Position(x, y)
        return position_t


    def normalize_angular(self, theta):
        while theta > math.pi:
            theta -= 2.0 * math.pi
        while theta < - math.pi:
            theta += 2.0 * math.pi

        return theta


    def visualize_pose(self):
        pose_marker = Marker()
        pose_marker.header.frame_id = 'map'
        pose_marker.header.stamp = self.get_clock().now().to_msg()
        pose_marker.ns = "robot_pose"
        pose_marker.id = 0
        pose_marker.type = Marker.TRIANGLE_LIST
        pose_marker.action = Marker.ADD
        
        pose_marker.scale.x = 1.0
        pose_marker.scale.y = 1.0
        pose_marker.scale.z = 1.0

        pose_marker.color.r = 0.0
        pose_marker.color.g = 0.0
        pose_marker.color.b = 1.0
        pose_marker.color.a = 1.0

        pose_marker.pose.position.x = self.robot_pose.position.x
        pose_marker.pose.position.y = self.robot_pose.position.y
        pose_marker.pose.position.z = 0.02

        pose_marker.pose.orientation.x = 0.0
        pose_marker.pose.orientation.y = 0.0
        pose_marker.pose.orientation.z = math.sin(0.5 * self.robot_pose.theta)
        pose_marker.pose.orientation.w = math.cos(0.5 * self.robot_pose.theta)

        length = 0.2
        width = 0.12

        tip = Point()
        tip.x = 0.66 * length
        tip.y = 0.0
        tip.z = 0.0

        backR = Point()
        backR.x = -0.33 * length
        backR.y = 0.5 * width
        backR.z = 0.0

        backL = Point()
        backL.x = -0.33 * length
        backL.y = -0.5 * width
        backL.z = 0.0

        pose_marker.points.append(tip)
        pose_marker.points.append(backR)
        pose_marker.points.append(backL)

        self.pose_visualizer.publish(pose_marker)


    def visualize_trajectory(self):
        if self.reference is None or self.mpc_result is None:
            return
        
        marker_array = MarkerArray()

        reference_marker = Marker()
        reference_marker.header.frame_id = 'map'
        reference_marker.header.stamp = self.get_clock().now().to_msg()
        reference_marker.ns = "reference"
        reference_marker.id = 0
        reference_marker.type = Marker.SPHERE_LIST
        reference_marker.action = Marker.ADD

        reference_marker.scale.x = 0.02 
        reference_marker.scale.y = 0.02
        reference_marker.scale.z = 0.02

        reference_marker.color.r = 0.0
        reference_marker.color.g = 0.2
        reference_marker.color.b = 0.0
        reference_marker.color.a = 0.8 

        reference_marker.pose.orientation.w = 1.0

        num_points = self.reference.shape[0] // 3

        for i in range(num_points):
            idx_x = i * 3 + 1
            idx_y = i * 3 + 2

            p = Point()
            p.x = float(self.reference[idx_x])
            p.y = float(self.reference[idx_y])
            p.z = 0.05
            reference_marker.points.append(p)  
        marker_array.markers.append(reference_marker)

        mpc_result_marker = Marker()
        mpc_result_marker.header.frame_id = 'map'
        mpc_result_marker.header.stamp = self.get_clock().now().to_msg()
        mpc_result_marker.ns = "mpc_result"
        mpc_result_marker.id = 0
        mpc_result_marker.type = Marker.LINE_STRIP  
        mpc_result_marker.action = Marker.ADD

        mpc_result_marker.scale.x = 0.05  

        mpc_result_marker.color.r = 0.0
        mpc_result_marker.color.g = 1.0
        mpc_result_marker.color.b = 0.0
        mpc_result_marker.color.a = 0.8

        mpc_result_marker.pose.orientation.w = 1.0

        num_points = self.mpc_result.shape[0] // 3

        for i in range(num_points):
            idx_x = i * 3 + 1
            idx_y = i * 3 + 2

            p = Point()
            p.x = float(self.mpc_result[idx_x])
            p.y = float(self.mpc_result[idx_y])
            p.z = 0.04
            mpc_result_marker.points.append(p)
        marker_array.markers.append(mpc_result_marker)

        self.track_visualizer.publish(marker_array)
    

    def visualize_track(self):
        if not self.waypoints or not self.edges:
            return

        marker_array = MarkerArray()

        waypoint_marker = Marker()
        waypoint_marker.header.frame_id = 'map'
        waypoint_marker.header.stamp = self.get_clock().now().to_msg()
        waypoint_marker.ns = "waypoints"
        waypoint_marker.id = 0
        waypoint_marker.type = Marker.CUBE_LIST
        waypoint_marker.action = Marker.ADD

        waypoint_marker.scale.x = 0.05
        waypoint_marker.scale.y = 0.05
        waypoint_marker.scale.z = 0.02

        waypoint_marker.color.r = 0.2
        waypoint_marker.color.g = 0.2
        waypoint_marker.color.b = 0.2
        waypoint_marker.color.a = 0.6

        waypoint_marker.pose.orientation.w = 1.0

        for waypoint in self.waypoints.values():
            p = Point()
            p.x = waypoint.pose.position.x
            p.y = waypoint.pose.position.y
            p.z = 0.0
            waypoint_marker.points.append(p)
        
        marker_array.markers.append(waypoint_marker)

        edge_id_offset = 1000

        for edge_id, edge in self.edges.items():
            edge_marker = Marker()
            edge_marker.header.frame_id = 'map'
            edge_marker.header.stamp = self.get_clock().now().to_msg()
            edge_marker.ns = "edges"
            edge_marker.id = edge_id_offset + int(edge_id)
            edge_marker.type = Marker.LINE_STRIP
            edge_marker.action = Marker.ADD

            edge_marker.scale.x = 0.02
            edge_marker.color.r = 0.5

            edge_marker.color.g = 0.5
            edge_marker.color.b = 0.5
            edge_marker.color.a = 0.3

            edge_marker.pose.orientation.w = 1.0

            start_node = self.waypoints.get(int(edge.start_node_id))
            end_node = self.waypoints.get(int(edge.end_node_id))

            p0 = start_node.pose.position
            p1 = edge.control1
            p2 = edge.control2
            p3 = end_node.pose.position

            steps = 20

            for i in range(steps+1):
                t = i / float(steps)

                bx = ((1-t)**3 * p0.x) + (3 * (1-t)**2 * t * p1.x) + (3 * (1-t) * t**2 * p2.x) + (t**3 * p3.x)
                by = ((1-t)**3 * p0.y) + (3 * (1-t)**2 * t * p1.y) + (3 * (1-t) * t**2 * p2.y) + (t**3 * p3.y)

                p = Point()
                p.x = bx
                p.y = by
                p.z = 0.0
                edge_marker.points.append(p)

            marker_array.markers.append(edge_marker)

        self.track_visualizer.publish(marker_array)


    def load_map_data(self, file_path):
        if not file_path:
            self.get_logger().error('map_file_path is not set or empty!')
            return
        
        self.get_logger().info(f'Loading map from: "{file_path}"')

        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            json_nodes = data.get("nodes", {})
            for node_id, node_data in json_nodes.items():
                self.waypoints[int(node_id)] = Waypoint(waypoint_id= (node_id), pose= State(position= Position(x=node_data["x"], y=node_data["y"]), theta=node_data["theta"]))

            json_edges = data.get("edges", {})
            for edge_id, edge_data in json_edges.items():
                self.edges[int(edge_id)] = Edge(start_node_id= int(edge_data["start"]),
                                            end_node_id= int(edge_data["end"]),
                                            control1= Position(x=edge_data["control1"]["x"], y=edge_data["control1"]["y"]),
                                            control2= Position(x=edge_data["control2"]["x"], y=edge_data["control2"]["y"]))

        except FileNotFoundError:
            self.get_logger().error(f'Map file not found at: {file_path}')
        except json.JSONDecodeError:
            self.get_logger().error(f'Error decoding JSON from: {file_path}')  
        except Exception as e:
            self.get_logger().error(f'Unexpected error loading map: {e}')


def main(args=None):
    rclpy.init(args=args)
    mpc_node = AgentNode()
    rclpy.spin(mpc_node)
    mpc_node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()