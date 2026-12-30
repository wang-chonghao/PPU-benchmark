#pragma once
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Word=uint32_t;
struct Walk {
    std::vector<Word> data;
    Word first, prefix, probe, last;
};

inline Walk make_walk(const std::string& pattern, Word count, Word step, Word start,
                      Word seed, Word rounds, Word pressure, Word refresh, Word target) {
    auto require=[](bool ok){ if(!ok) throw std::invalid_argument("bad cache line walk"); };
    require(count>=8 && step>=64 && step%64==0 && start%64==0 && start<1024);
    std::mt19937 rng(seed);
    Walk w{};
    if (pattern=="regular" || pattern=="jitter") {
        // One sector per bin. Jitter randomizes the low bits, not just the order.
        require(rounds<=32 && uint64_t(count)*step+start <= (2ull<<30));
        require(!pressure && !refresh && !target);
        w.data.resize((size_t(count)*step+start)/4);
        std::vector<Word> ids(count);
        for (Word i=0;i<count;++i) {
            Word j=pattern=="jitter" ? rng()%(step/64) : 0;
            ids[i]=(i*step+start+j*64)/4;
        }
        std::shuffle(ids.begin(),ids.end(),rng);
        w.first=w.last=ids.front();
        w.prefix=count;
        w.probe=rounds*count;
        for (Word i=0;i<count;++i) w.data[ids[i]]=ids[(i+1)%count];
    } else {
        // Two equally large arms. Only the choice of refreshed arm varies.
        // Word 0 primes A/B, word 1 refreshes A, word 2 probes the fixed arm.
        require(pattern=="evict" && start+step<1024 && refresh<=1 && target<=1);
        require(rounds<=1 && count<=65536 && pressure<=(1u<<24) && pressure%16==0);
        const Word base=2*count*256;
        w.data.resize(base+size_t(pressure)*16);
        std::vector<Word> rows(2*count), noise(pressure/8), path;
        std::iota(rows.begin(),rows.end(),0);
        std::shuffle(rows.begin(),rows.end(),rng);
        std::iota(noise.begin(),noise.end(),0);
        std::shuffle(noise.begin(),noise.end(),rng);
        // Randomize the 512B half whenever both addresses still fit.
        auto anchor=[&](Word i){
            Word half=(start+step<512 ? ((rows[i]*0x9e3779b9u)>>31)*128 : 0);
            return rows[i]*256+start/4+half;
        };
        auto press=[&](Word from, Word to) {
            // Do not accidentally refresh the first wave with its other sectors.
            for (Word i=from;i<to;++i)
                for (Word j=0;j<8;++j) path.push_back(base+(noise[i]*8+j)*16);
        };
        for (Word i=0;i<count;++i) {
            for (Word j:{i,i+count}) {
                path.push_back(anchor(j));
                path.push_back(anchor(j)+step/4);
            }
        }
        press(0,pressure/16);
        for (Word i=0;i<count;++i) path.push_back(anchor(i+(refresh ? 0 : count))+1);
        press(pressure/16,pressure/8);
        w.first=path.front();
        w.prefix=Word(path.size());
        w.probe=rounds*count;
        for (Word i=0;i<count;++i) path.push_back(anchor(i)+target*step/4+2);
        // Identical pointer contents for prefix-only and prefix+probe runs.
        w.last=rounds ? 0xfedcba98u : path[w.prefix];
        for (size_t i=0;i<path.size();++i) {
            require(path[i]<w.data.size() && w.data[path[i]]==0);
            w.data[path[i]]=i+1<path.size()?path[i+1]:0xfedcba98u;
        }
    }
    Word v=w.first;
    for (Word i=0;i<w.prefix+w.probe;++i) v=w.data.at(v);
    require(v==w.last);
    return w;
}
