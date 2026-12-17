Description of the Database
===========================

Content: 		Recording of an about 1-minute musical piece on the cello, using three open strings (A3,D3,G2)
			Synchronised recordings comparing one human-player and two robot performances. 
Piece: 			Adaptation of the cello part of the movement 'Spring' in the 'The Four Seasons' by A. Vivaldi
Place of recording: 	Department of Music Acoustics, mdw - University of Music and Performing Arts Vienna, February 2023
Related publication:	Montserrat Pàmies-Vilà, Alexader Mayer, Ewa Matusiak and Vasileios Chatziioannou (2024)
			"A method for the reproduction of cello bow kinematics using a robotic arm and motion capture" 

Player > Human performance recorded with one professional player
Case A > Robot performance with t_z = 16 mm
Case B > Robot performance with t_z = 15 mm (in case B the bow is closer to the instrument than in case A)

Motion capture data (given in meters with respect to the robot coordinate frame, Fs = 240 fps):
Recorded with OptiTrack Prime 13 cameras.
The dataset shows first the time, and then the position of each marker (x, y, z).
Therefore, the columns are named as:
'Time_s','MTip_x','MTip_y','MTip_z','MFrog_x','MFrog_y','MFrog_z',
	'MBow_A_x','MBow_A_y','MBow_A_z', 'MBow_B_x','MBow_B_y','MBow_B_z','MBow_C_x','MBow_C_y','MBow_C_z',
	'MNut_x','MNut_y','MNut_z','MBridge_x','MBridge_y','MBridge_z'.

Markers MTip, MFrog, MBow_A, MBow_B and MBow_C are placed on the bow.
Marker MNut is placed at the upper side of the strings on the nut (N), marker MBridge is placed at the top of the bridge (S).

Sound (Fs = 44100 Hz):
The sound was recorded using a microphone (ROGA Instruments RG50) at 45 cm in front of the instrument. 

This research was funded in whole or in part by the Austrian Science Fund (FWF) [10.55776/P34852 and 10.55776/T1295].
