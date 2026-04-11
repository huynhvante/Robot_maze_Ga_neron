def make_robot_sdf(robot_name, index):
    scan_topic = f"/{robot_name}/scan"
    palette = [
        "0.2 0.8 0.2 1", "0.2 0.4 0.9 1", "0.9 0.8 0.1 1",
        "0.9 0.2 0.8 1", "0.1 0.9 0.9 1", "0.9 0.5 0.1 1"
    ]
    color = palette[index % len(palette)]
    t_fl = f"/model/{robot_name}/wheel/fl/cmd"
    t_fr = f"/model/{robot_name}/wheel/fr/cmd"
    t_rl = f"/model/{robot_name}/wheel/rl/cmd"
    t_rr = f"/model/{robot_name}/wheel/rr/cmd"
    bitmask = hex(robot_bitmask(index))
    return f"""<?xml version="1.0" ?>
<sdf version="1.6">
<model name="{robot_name}" xmlns:gz="http://gazebosim.org/schema">
    <pose>0 0 0.05 0 0 0</pose>
    <link name="chassis">
    <pose>0 0 0.025 0 0 0</pose>
    <inertial><mass>0.25</mass>
        <inertia><ixx>0.0003776</ixx><ixy>0</ixy><ixz>0</ixz>
                <iyy>0.0013542</iyy><iyz>0</iyz><izz>0.0016276</izz></inertia>
    </inertial>
    <visual name="visual">
        <geometry><box><size>0.25 0.125 0.05</size></box></geometry>
        <material><ambient>{color}</ambient><diffuse>{color}</diffuse>
        <specular>0.3 0.3 0.3 1</specular></material>
    </visual>
    <!-- bitmask={bitmask}: robot_i & robot_j=0 → xuyên qua; & 0xFFFF(tường)≠0 → va tường -->
    <collision name="collision">
        <geometry><box><size>0.25 0.125 0.05</size></box></geometry>
        <surface>
            <friction><ode><mu>0.8</mu><mu2>0.8</mu2></ode></friction>
            <contact>
                <collide_bitmask>{bitmask}</collide_bitmask>
                <ode><kp>100000</kp><kd>1</kd><min_depth>0.001</min_depth></ode>
            </contact>
        </surface>
    </collision>
    </link>

    <link name="lidar_link">
    <pose>0.10 0 0.06 0 0 0</pose>
    <inertial><mass>0.02</mass>
        <inertia><ixx>0.00001</ixx><ixy>0</ixy><ixz>0</ixz>
                <iyy>0.00001</iyy><iyz>0</iyz><izz>0.00001</izz></inertia>
    </inertial>
    <visual name="lidar_vis">
        <geometry><cylinder><radius>0.015</radius><length>0.02</length></cylinder></geometry>
        <material><ambient>0.1 0.1 0.1 1</ambient></material>
    </visual>
    <sensor name="lidar" type="gpu_lidar">
        <pose>0 0 0.015 0 0 0</pose>
        <always_on>true</always_on>
        <visualize>true</visualize>
        <update_rate>10</update_rate>
        <topic>{scan_topic}</topic>
        <gz_frame_id>{robot_name}/lidar_link</gz_frame_id>
        <lidar>
        <scan>
            <horizontal>
            <samples>{LIDAR_SAMPLES}</samples><resolution>1</resolution>
            <min_angle>0</min_angle><max_angle>6.28319</max_angle>
            </horizontal>
        </scan>
        <range><min>0.05</min><max>12.0</max><resolution>0.01</resolution></range>
        <noise><type>gaussian</type><mean>0.0</mean><stddev>0.005</stddev></noise>
        </lidar>
    </sensor>
    </link>

    <joint name="lidar_joint" type="fixed">
    <parent>chassis</parent><child>lidar_link</child>
    </joint>

    <!-- ═══ BÁNH TRƯỚC TRÁI ═══ -->
    <link name="front_left_wheel">
    <pose>0.08 0.0725 -0.025 -1.5708 0 0</pose>
    <inertial><mass>0.04</mass>
        <inertia><ixx>7.58e-6</ixx><ixy>0</ixy><ixz>0</ixz>
                <iyy>7.58e-6</iyy><iyz>0</iyz><izz>1.25e-5</izz></inertia>
    </inertial>
    <visual name="visual"><pose>0 0 0 1.5708 0 0</pose>
        <geometry><mesh>
        <uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Mecanum lift/tip/files/meshes/mecanum_wheel_left.STL</uri>
        <scale>0.0005 0.0005 0.0005</scale>
        </mesh></geometry>
        <material><ambient>0.15 0.15 0.15 1</ambient></material>
    </visual>
    <collision name="col">
        <geometry><sphere><radius>0.025</radius></sphere></geometry>
        <surface><friction><ode><mu>1.0</mu><mu2>0.0</mu2>
        <fdir1 gz:expressed_in="chassis">1 -1 0</fdir1>
        </ode></friction>
        <contact><collide_bitmask>{bitmask}</collide_bitmask></contact>
        </surface>
    </collision>
    </link>

    <!-- ═══ BÁNH SAU TRÁI ═══ -->
    <link name="rear_left_wheel">
    <pose>-0.08 0.0725 -0.025 -1.5708 0 0</pose>
    <inertial><mass>0.04</mass>
        <inertia><ixx>7.58e-6</ixx><ixy>0</ixy><ixz>0</ixz>
                <iyy>7.58e-6</iyy><iyz>0</iyz><izz>1.25e-5</izz></inertia>
    </inertial>
    <visual name="visual"><pose>0 0 0 1.5708 0 0</pose>
        <geometry><mesh>
        <uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Mecanum lift/tip/files/meshes/mecanum_wheel_right.STL</uri>
        <scale>0.0005 0.0005 0.0005</scale>
        </mesh></geometry>
        <material><ambient>0.15 0.15 0.15 1</ambient></material>
    </visual>
    <collision name="col">
        <geometry><sphere><radius>0.025</radius></sphere></geometry>
        <surface><friction><ode><mu>1.0</mu><mu2>0.0</mu2>
        <fdir1 gz:expressed_in="chassis">1 1 0</fdir1>
        </ode></friction>
        <contact><collide_bitmask>{bitmask}</collide_bitmask></contact>
        </surface>
    </collision>
    </link>

    <!-- ═══ BÁNH TRƯỚC PHẢI ═══ -->
    <link name="front_right_wheel">
    <pose>0.08 -0.0725 -0.025 -1.5708 0 0</pose>
    <inertial><mass>0.04</mass>
        <inertia><ixx>7.58e-6</ixx><ixy>0</ixy><ixz>0</ixz>
                <iyy>7.58e-6</iyy><iyz>0</iyz><izz>1.25e-5</izz></inertia>
    </inertial>
    <visual name="visual"><pose>0 0 0 1.5708 0 0</pose>
        <geometry><mesh>
        <uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Mecanum lift/tip/files/meshes/mecanum_wheel_right.STL</uri>
        <scale>0.0005 0.0005 0.0005</scale>
        </mesh></geometry>
        <material><ambient>0.15 0.15 0.15 1</ambient></material>
    </visual>
    <collision name="col">
        <geometry><sphere><radius>0.025</radius></sphere></geometry>
        <surface><friction><ode><mu>1.0</mu><mu2>0.0</mu2>
        <fdir1 gz:expressed_in="chassis">1 1 0</fdir1>
        </ode></friction>
        <contact><collide_bitmask>{bitmask}</collide_bitmask></contact>
        </surface>
    </collision>
    </link>

    <!-- ═══ BÁNH SAU PHẢI ═══ -->
    <link name="rear_right_wheel">
    <pose>-0.08 -0.0725 -0.025 -1.5708 0 0</pose>
    <inertial><mass>0.04</mass>
        <inertia><ixx>7.58e-6</ixx><ixy>0</ixy><ixz>0</ixz>
                <iyy>7.58e-6</iyy><iyz>0</iyz><izz>1.25e-5</izz></inertia>
    </inertial>
    <visual name="visual"><pose>0 0 0 1.5708 0 0</pose>
        <geometry><mesh>
        <uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Mecanum lift/tip/files/meshes/mecanum_wheel_left.STL</uri>
        <scale>0.0005 0.0005 0.0005</scale>
        </mesh></geometry>
        <material><ambient>0.15 0.15 0.15 1</ambient></material>
    </visual>
    <collision name="col">
        <geometry><sphere><radius>0.025</radius></sphere></geometry>
        <surface><friction><ode><mu>1.0</mu><mu2>0.0</mu2>
        <fdir1 gz:expressed_in="chassis">1 -1 0</fdir1>
        </ode></friction>
        <contact><collide_bitmask>{bitmask}</collide_bitmask></contact>
        </surface>
    </collision>
    </link>

    <!-- ═══ KHỚP NỐI BÁNH (revolute) ═══ -->
    <joint name="front_left_wheel_joint"  type="revolute">
    <parent>chassis</parent><child>front_left_wheel</child>
    <axis><xyz>0 0 1</xyz>
        <limit><lower>-1.79769e+308</lower><upper>1.79769e+308</upper></limit></axis>
    </joint>
    <joint name="front_right_wheel_joint" type="revolute">
    <parent>chassis</parent><child>front_right_wheel</child>
    <axis><xyz>0 0 1</xyz>
        <limit><lower>-1.79769e+308</lower><upper>1.79769e+308</upper></limit></axis>
    </joint>
    <joint name="rear_left_wheel_joint"   type="revolute">
    <parent>chassis</parent><child>rear_left_wheel</child>
    <axis><xyz>0 0 1</xyz>
        <limit><lower>-1.79769e+308</lower><upper>1.79769e+308</upper></limit></axis>
    </joint>
    <joint name="rear_right_wheel_joint"  type="revolute">
    <parent>chassis</parent><child>rear_right_wheel</child>
    <axis><xyz>0 0 1</xyz>
        <limit><lower>-1.79769e+308</lower><upper>1.79769e+308</upper></limit></axis>
    </joint>

    <!--
    ═══════════════════════════════════════════════════════════
     ĐIỀU KHIỂN 4 BÁNH TRỰC TIẾP (thay thế MecanumDrive)
     Mỗi bánh có 1 JointController riêng nhận tốc độ góc (rad/s)
     qua topic Float64 — KHÔNG dùng vận tốc góc tổng (wz)
    ═══════════════════════════════════════════════════════════ -->
    <plugin filename="gz-sim-joint-controller-system"
            name="gz::sim::systems::JointController">
        <joint_name>front_left_wheel_joint</joint_name>
        <use_force_commands>false</use_force_commands>
        <topic>{t_fl}</topic>
    </plugin>
    <plugin filename="gz-sim-joint-controller-system"
            name="gz::sim::systems::JointController">
        <joint_name>front_right_wheel_joint</joint_name>
        <use_force_commands>false</use_force_commands>
        <topic>{t_fr}</topic>
    </plugin>
    <plugin filename="gz-sim-joint-controller-system"
            name="gz::sim::systems::JointController">
        <joint_name>rear_left_wheel_joint</joint_name>
        <use_force_commands>false</use_force_commands>
        <topic>{t_rl}</topic>
    </plugin>
    <plugin filename="gz-sim-joint-controller-system"
            name="gz::sim::systems::JointController">
        <joint_name>rear_right_wheel_joint</joint_name>
        <use_force_commands>false</use_force_commands>
        <topic>{t_rr}</topic>
    </plugin>

    <!-- Odometry để đo vị trí robot (pose_publisher) -->
    <plugin filename="gz-sim-pose-publisher-system"
            name="gz::sim::systems::PosePublisher">
        <publish_link_pose>false</publish_link_pose>
        <publish_nested_model_pose>false</publish_nested_model_pose>
        <publish_model_pose>true</publish_model_pose>
        <update_frequency>10</update_frequency>
    </plugin>

</model>
</sdf>
"""