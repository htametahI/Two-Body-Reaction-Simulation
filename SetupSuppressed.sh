#!/bin/bash

# check if the user provided a directory where the suppressed files are installed, otherwise use standard 'suppressed'
if [ -z "$1" ]; then
	supp_dir="suppressed"
else
	supp_dir=$1
fi

# to set the link properly, we need to convert the potentially relative path to an absolute path
supp_dir=$(cd $supp_dir; pwd)

# check that the two suppressed files exist 
if [[ ! -f $supp_dir/DetectionSystemGriffinSuppressed.cc || ! -f $supp_dir/DetectorConstructionSuppressed.cc ]]; then
	echo "Cant find the files DetectorSystemGriffinSuppressed and/or DetectorConstructionSuppressed in $supp_dir !"
	exit;
fi

# at this point the directory with the suppressed files should have been set up correctly, so we just need to set the links
ln -sf $supp_dir/DetectionSystemGriffinSuppressed.cc src/DetectionSystemGriffinSuppressed.cc
ln -sf $supp_dir/DetectorConstructionSuppressed.cc src/DetectorConstructionSuppressed.cc

echo "The suppressed files are set up, you can now compile the simulation!"

exit;
