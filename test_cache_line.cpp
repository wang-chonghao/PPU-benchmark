// Host-only geometry checks, compiled by test_cache_line.py.
#include "cache_line_walk.h"
#include <cassert>
#include <set>

static std::vector<Word> trace(const Walk& w) {
    std::vector<Word> result;
    Word x=w.first;
    for (Word i=0;i<w.prefix+w.probe;++i) {
        result.push_back(x/16); // 64 B sectors
        x=w.data.at(x);
    }
    assert(x==w.last);
    return result;
}

int main() {
    for (Word seed:{17,947}) {
        for (Word step:{64,128,256,512,1024}) {
            for (auto mode:{"regular","jitter"}) {
                auto w=make_walk(mode,333,step,64,seed,2,0,0,0);
                auto slots=trace(w);
                std::set<Word> bins;
                for (Word i=0;i<333;++i) {
                    assert(slots[i]==slots[i+333] && slots[i]==slots[i+666]);
                    bins.insert((slots[i]-1)/(step/64));
                }
                assert(bins.size()==333 && *bins.rbegin()==332);
            }
        }
        constexpr Word n=16;
        for (Word pressure:{0,1024,2560}) {
            for (Word start:{0,64,192,448}) {
                for (Word step:{64,128,256,512}) {
                    for (Word probe:{0,1}) {
                        auto hot=make_walk("evict",n,step,start,seed,1,pressure,1,probe);
                        auto ref=make_walk("evict",n,step,start,seed,0,pressure,1,probe);
                        auto cold=make_walk("evict",n,step,start,seed,1,pressure,0,probe);
                        auto a=trace(hot), b=trace(cold);
                        assert(ref.data==hot.data && ref.prefix==hot.prefix);
                        assert(hot.prefix==5*n+pressure && hot.probe==n);
                        Word halfway=4*n+pressure/2;
                        std::set<Word> unique;
                        for (Word i=0;i<a.size();++i) {
                            if (i>=halfway && i<halfway+n) continue;
                            assert(a[i]==b[i]);
                            if (i<hot.prefix) assert(unique.insert(a[i]).second);
                        }
                        for (Word i=0;i<n;++i) {
                            assert(a[4*i+1]-a[4*i]==step/64);
                            assert(a[4*i]%8==start/64);
                            assert(a[halfway+i]==a[4*i]);
                            assert(b[halfway+i]==b[4*i+2]);
                            assert(a[hot.prefix+i]==a[4*i+probe]);
                        }
                    }
                }
            }
        }
    }
}
