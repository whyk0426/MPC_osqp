import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    package_share_dir = get_package_share_directory('mpc_osqp')
    map_file_path = os.path.join(package_share_dir, 'config', 'map.json')
    rviz_config_path = os.path.join(package_share_dir, 'config', 'mpc_osqp.rviz')

    mpc_node = Node(
        package= 'mpc_osqp',
        executable= 'mpc_node',
        name= 'mpc_node',
        output= 'screen',
        parameters=[
            {'map_file_path': map_file_path}
        ],
    )
    rviz_node = Node(
        package= 'rviz2',
        executable= 'rviz2',
        name= 'rviz2',
        output= 'screen',
        arguments= ['-d', rviz_config_path],
    )

    return LaunchDescription([
        mpc_node,
        rviz_node,
    ])


    

