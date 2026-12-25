#include "batcher.hpp"
#include "model.hpp"
#include <charconv>
#include <iomanip>
#include <iostream>
#include <string>
#include <set>
#include <string_view>
using namespace lab;

struct Options {
    Config cfg;
    size_t n = 5000;
    int rate = 20000;
    Us budget{50000};
};
int number(std::string_view s, int min, int max) {
    int x = 0;
    auto e = std::from_chars(s.begin(),s.end(),x);
    if (e.ec!=std::errc{} || e.ptr!=s.end() || x<min || x>max)
        throw std::invalid_argument("out of range: "+std::string(s));
    return x;
}
Options parse(int argc, char** argv) {
    Options opt;
    for (int i=1; i<argc; i+=2) {
        std::string key = argv[i];
        if (i+1 >= argc) throw std::invalid_argument("missing value for "+key);
        std::string val = argv[i+1];
        if (key=="--requests") opt.n = number(val,1,200000);
        else if (key=="--batch") opt.cfg.batch = number(val,1,1024);
        else if (key=="--capacity") opt.cfg.capacity = number(val,1,200000);
        else if (key=="--wait-us") opt.cfg.wait = Us(number(val,0,1000000));
        else if (key=="--budget-us") opt.budget = Us(number(val,0,60000000));
        else if (key=="--rate") opt.rate = number(val,0,10000000);
        else throw std::invalid_argument("unknown option: "+key);
    }
    return opt;
}
int64_t percentile(const std::vector<int64_t>& sorted, size_t p) {
    if (sorted.empty()) return -1;
    return sorted[(p*sorted.size()+99)/100-1];
}

int main(int argc, char** argv) try {
    if (argc==2 && std::string(argv[1])=="--help") {
        std::cout << "bench [--requests 5000] [--rate 20000] [--batch 8] [--wait-us 200]"
                     " [--capacity 256] [--budget-us 50000]\n"
                     "rate=0: burst mode. Latency percentiles use successful replies only.\n";
        return 0;
    }
    auto o=parse(argc,argv);
    Samples samples;
    Classifier model;
    if (!matches(model({samples.data[0]})[0],samples.expected[0]))
        throw std::runtime_error("model self-check failed");
    Batcher<Pixels,Scores> server(o.cfg,std::cref(model));
    std::vector<std::future<Reply<Scores>>> futures;
    futures.reserve(o.n);
    std::vector<int64_t> latency, queue;
    std::vector<Reply<Scores>> replies;
    replies.reserve(o.n);
    const auto begin=Clock::now();
    for (size_t i=0; i<o.n; ++i) {
        if (o.rate) {
            auto target=begin+std::chrono::nanoseconds(1000000000LL*i/o.rate);
            if (Clock::now() < target) std::this_thread::sleep_until(target);
        }
        futures.emplace_back(server.submit(samples.data[i%samples.data.size()],o.budget));
    }
    for (auto& f:futures) replies.push_back(f.get());
    const double seconds=std::chrono::duration<double>(Clock::now()-begin).count();
    server.close();
    size_t full=0, timeout=0, errors=0, dispatched=0;
    std::set<uint64_t> ids;
    for (size_t i=0; i<replies.size(); ++i) {
        const auto& r=replies[i];
        if (r.batch_id) { ids.insert(r.batch_id); ++dispatched; }
        if (r.status==Status::full) ++full;
        else if (r.status==Status::timeout) ++timeout;
        else if (r.status!=Status::ok || !r.output ||
                 !matches(*r.output,samples.expected[i%samples.data.size()])) ++errors;
        else { latency.push_back(r.latency_us); queue.push_back(r.queue_us); }
    }
    std::sort(latency.begin(),latency.end());
    std::sort(queue.begin(),queue.end());
    std::cout << "requests,rate_target,batch_limit,wait_us,capacity,budget_us,ok,full,timeout,"
                 "errors,batches,mean_batch,success_per_s,p50_us,p95_us,p99_us,queue_p95_us\n";
    std::cout << o.n << ',' << o.rate << ',' << o.cfg.batch << ',' << o.cfg.wait.count() << ','
              << o.cfg.capacity << ',' << o.budget.count() << ',' << latency.size() << ','
              << full << ',' << timeout << ',' << errors << ',' << ids.size() << ','
              << std::fixed << std::setprecision(2)
              << (ids.empty()? 0.0:static_cast<double>(dispatched)/ids.size()) << ','
              << latency.size()/seconds << ',' << percentile(latency,50) << ','
              << percentile(latency,95) << ',' << percentile(latency,99) << ','
              << percentile(queue,95) << '\n';
    return errors ? 1:0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 2;
}
