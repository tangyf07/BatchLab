#include "batcher.hpp"
#include "model.hpp"
#include <iostream>
#include <atomic>
#include <string>
using namespace lab;
using namespace std::chrono_literals;
using Service = Batcher<int,int>;
using Vec = std::vector<int>;
auto echo=[](const Vec& x) {return x;};
#define CHECK(cond) do { if (!(cond)) throw std::runtime_error(#cond); } while(false)

void real_model() {
    Samples examples;
    Classifier model;
    Batcher<Pixels,Scores> s({8,64,20ms},std::cref(model));
    std::vector<std::future<Reply<Scores>>> pending;
    for (auto& x : examples.data) pending.push_back(s.submit(x,5s));
    for (size_t i=0;i<pending.size();++i) {
        auto r=pending[i].get();
        CHECK(r.status==Status::ok && r.output && matches(*r.output,examples.expected[i]));
        CHECK(r.batch_size <= 8 && r.latency_us >= r.queue_us);
    }
}
void full_batch() {
    Service s({3,8,2s},echo);
    auto a=s.submit(1,5s), b=s.submit(2,5s), c=s.submit(3,5s);
    auto x=a.get(), y=b.get(), z=c.get();
    CHECK(x.batch_size==3 && x.batch_id==y.batch_id && y.batch_id==z.batch_id);
    CHECK(x.output==1 && y.output==2 && z.output==3);
}
void window_flush() {
    Service s({8,8,3ms},echo);
    auto f=s.submit(9,5s);
    CHECK(f.wait_for(2s)==std::future_status::ready);
    auto x=f.get();
    CHECK(x.output==9 && x.batch_size==1 && x.queue_us>=3000);
}
void short_deadline() {
    Service s({8,8,3s},echo);
    auto f=s.submit(12,1s);
    CHECK(f.wait_for(1s)==std::future_status::ready && f.get().output==12);
    CHECK(s.submit(44,0us).get().status==Status::timeout);
}
void close_drains() {
    Service s({8,8,4s},echo);
    auto f=s.submit(11,10s);
    s.close(); s.close();
    CHECK(f.wait_for(1s)==std::future_status::ready && f.get().output==11);
    CHECK(s.submit(22,5s).get().status==Status::closed);
}
void pressure() {
    std::promise<void> entered, release;
    auto gate=release.get_future().share();
    Service s({1,2,0us},[&](const Vec& x) {
        if (x[0]==0) { entered.set_value(); gate.wait(); }
        return x;
    });
    auto first=s.submit(0,10s);
    entered.get_future().wait();
    auto expired=s.submit(1,1ms);
    auto last=s.submit(2,10s);
    auto overflow=s.submit(3,10s);
    bool now=overflow.wait_for(0s)==std::future_status::ready;
    std::this_thread::sleep_for(5ms);
    release.set_value();
    CHECK(now && overflow.get().status==Status::full);
    CHECK(first.get().output==0 && last.get().output==2);
    auto dropped=expired.get();
    CHECK(dropped.status==Status::timeout && !dropped.output && !dropped.batch_id);
}
void late_output() {
    Service s({1,1,0us},[](const Vec& x){std::this_thread::sleep_for(25ms);return x;});
    auto r=s.submit(1,10ms).get();
    CHECK(r.status==Status::timeout && !r.output && r.batch_id!=0);
}
void backend_failure() {
    Service s({1,4,0us},[](const Vec& x) {
        if (x[0]==1) throw std::runtime_error("test");
        if (x[0]==2) return Vec{};
        return x;
    });
    CHECK(s.submit(1,3s).get().status==Status::backend_error);
    CHECK(s.submit(2,3s).get().status==Status::backend_error);
    CHECK(s.submit(3,3s).get().output==3);
}
void concurrent_clients() {
    Service s({16,4096,150us},[](Vec x){ for(auto& n:x) n*=2;return x; });
    std::vector<std::thread> producers;
    std::atomic<int> correct{0};
    for (int i=0;i<4;++i) producers.emplace_back([&,i]{
        std::vector<std::future<Reply<int>>> fs;
        for (int j=0;j<500;++j) fs.push_back(s.submit(500*i+j,10s));
        for (int j=0;j<500;++j) {
            auto reply=fs[j].get();
            if (reply.output==2*(500*i+j) && reply.batch_size<=16) ++correct;
        }
    });
    for (auto& p:producers) p.join();
    CHECK(correct==2000);
}
void validation() {
    try { Service bad({0,2,0us},echo); } catch (const std::invalid_argument&) {return;}
    throw std::runtime_error("zero batch limit accepted");
}
int main() {
    int failures=0;
    auto test=[&](const char* name,auto fn) {
        try {fn(); std::cout<<"PASS "<< name <<'\n';}
        catch(const std::exception& e){++failures;std::cerr<<"FAIL "<<name<<" "<<e.what()<<'\n';}
    };
    test("model agrees with NumPy",real_model);
    test("batch fills and output order",full_batch);
    test("timer flush",window_flush);
    test("short deadline",short_deadline);
    test("graceful shutdown",close_drains);
    test("backpressure and queue expiry",pressure);
    test("late backend result",late_output);
    test("backend exception and wrong output size",backend_failure);
    test("four producers, 2000 requests",concurrent_clients);
    test("invalid settings",validation);
    return failures ? 1:0;
}
