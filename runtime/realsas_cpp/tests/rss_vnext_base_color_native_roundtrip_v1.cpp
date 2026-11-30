#include "../src/rss_vnext_base_color_native_transport_v1.hpp"
#include <fstream>
#include <iostream>
#include <iterator>
namespace n=realsas::rss_base_color_native_v1;
int main(int argc,char**argv){
    if(argc!=3)return 3;
    std::ifstream in(argv[1],std::ios::binary);
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),{});
    n::Identity id{std::string(64,'a'),std::string(64,'b'),std::string(64,'c'),std::string(64,'d'),5,2,16,8};
    std::vector<n::bc::UV> uv(2);
    try{
        auto p=n::decode(bytes,id,uv);
        std::ofstream out(argv[2],std::ios::binary);
        for(auto v:p.rgb){out.put(char(v&255));out.put(char(v>>8));}
        for(auto m:p.support)out.put(char(m));
        if(!out)return 3;
    }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
}
