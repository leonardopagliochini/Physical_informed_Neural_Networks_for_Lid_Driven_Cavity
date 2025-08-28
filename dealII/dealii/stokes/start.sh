export mkPrefix=/u/sw/ && source ${mkPrefix}/etc/profile && module load gcc-glibc
module load dealii
rm -rf build 
mkdir build 
cd build 
cmake ..
make 
