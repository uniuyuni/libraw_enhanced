#include <libraw/libraw.h>
#include <cstdio>
int main(int argc,char**argv){if(argc!=2)return 1;LibRaw r;if(r.open_file(argv[1]))return 2;for(int y=0;y<6;y++)for(int x=0;x<6;x++){int c=r.COLOR(y,x);std::printf("%d%c",c==3?1:c,x==5?10:32);}return 0;}
