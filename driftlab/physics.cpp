#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <mujoco/mujoco.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using namespace std;
template<class T> using Array = py::array_t<T, py::array::c_style>;
using Model = unique_ptr<mjModel, decltype(&mj_deleteModel)>;
using Data = unique_ptr<mjData, decltype(&mj_deleteData)>;
enum Task {Hopper, Walker, Cheetah, Ant, Human};

class Pool {
    Task task;
    int n, g, obs, act, skip, threads, torso;
    Model base{nullptr, mj_deleteModel};
    vector<Model> models;
    vector<Data> data, scratch;
    vector<int> groups, age;
    vector<mt19937_64> rng;
    vector<array<double,2>> last;
    vector<unsigned char> dirty;
    vector<double> returns;
    double bound, cost, survival, sigma;

    void params(const double* factors) {
        for (int j=0; j<g; ++j) {
            const auto mass = factors[2*j], friction = factors[2*j+1];
            if (!(mass>0 && friction>0)) throw invalid_argument("invalid physics factors");
            dirty[j] = last[j][0]!=mass || last[j][1]!=friction;
            if (!dirty[j]) continue;
            auto* m = models[j].get();
            for (int b=0; b<m->nbody; ++b) m->body_mass[b]=base->body_mass[b]*mass;
            for (int d=0; d<m->nv; ++d) {
                m->dof_frictionloss[d]=base->dof_frictionloss[d]*friction;
                m->dof_damping[d]=base->dof_damping[d]*friction;
            }
            mj_setConst(m, scratch[j].get());
            last[j]={mass,friction};
        }
    }

    void start(int i, const double* state) {
        auto* m=models[groups[i]].get();
        auto* d=data[i].get();
        mj_resetData(m,d);
        if (state) {
            copy_n(state,m->nq,d->qpos);
            copy_n(state+m->nq,m->nv,d->qvel);
        } else {
            uniform_real_distribution<double> u(-sigma,sigma);
            normal_distribution<double> z(0.,sigma);
            for (int k=0;k<m->nq;++k) d->qpos[k]+=u(rng[i]);
            for (int k=0;k<m->nv;++k)
                d->qvel[k]+=(task==Cheetah || task==Ant) ? z(rng[i]) : u(rng[i]);
        }
        mj_forward(m,d);
        age[i]=0;
    }

    void observe(const mjModel* m, const mjData* d, float* out) const {
        int exclude = task==Ant || task==Human ? 2 : 1;
        out=copy(d->qpos+exclude,d->qpos+m->nq,out);
        for (int k=0;k<m->nv;++k)
            *out++=(task==Hopper || task==Walker) ? clamp(d->qvel[k],-10.,10.) : d->qvel[k];
        if (task==Human) {
            out=copy_n(d->cinert,10*m->nbody,out);
            out=copy_n(d->cvel,6*m->nbody,out);
            out=copy_n(d->qfrc_actuator,m->nv,out);
            copy_n(d->cfrc_ext,6*m->nbody,out);
        }
    }

    bool healthy(const mjModel* m, const mjData* d) const {
        const double* q=d->qpos;
        if (task==Cheetah) return true;
        if (task==Ant) return q[2]>=.2 && q[2]<=1.;
        if (task==Human) return q[2]>1. && q[2]<2.;
        if (task==Walker) return q[1]>.8 && q[1]<2. && abs(q[2])<1.;
        if (q[1]<=.7 || abs(q[2])>=.2) return false;
        for (int i=2; i<m->nq; ++i) if (abs(q[i])>=100) return false;
        for (int i=0; i<m->nv; ++i) if (abs(d->qvel[i])>=100) return false;
        return true;
    }

    double x(const mjModel* m, const mjData* d) const {
        if (task==Ant) return d->xpos[3*torso];
        if (task!=Human) return d->qpos[0];
        double total=0, weighted=0;
        for (int k=0;k<m->nbody;++k) {
            total+=m->body_mass[k];
            weighted+=m->body_mass[k]*d->xipos[3*k];
        }
        return weighted/total;
    }

public:
    Pool(string name, string xml, vector<int> group, vector<uint64_t> seeds, int workers)
        : n(group.size()), threads(workers), groups(group), age(n), returns(n) {
        if (!n || seeds.size()!=group.size() || workers<1 || *min_element(group.begin(),group.end())<0)
            throw invalid_argument("invalid dimensions");
        g=*max_element(group.begin(),group.end())+1;
        if (name=="Hopper-v4") task=Hopper;
        else if (name=="Walker2d-v4") task=Walker;
        else if (name=="HalfCheetah-v4") task=Cheetah;
        else if (name=="Ant-v4") task=Ant;
        else if (name=="Humanoid-v4") task=Human;
        else throw invalid_argument(name);
        char error[1024]{};
        base.reset(mj_loadXML(xml.c_str(), nullptr, error, sizeof(error)));
        if (!base) throw runtime_error(error);
        obs=base->nq+base->nv-((task==Ant||task==Human)?2:1);
        if (task==Human) obs+=22*base->nbody+base->nv;
        act=base->nu;
        torso=mj_name2id(base.get(),mjOBJ_BODY,"torso");
        if (torso<0) throw invalid_argument("missing torso");
        skip=(task==Hopper||task==Walker)?4:5;
        bound=task==Human?.4:1.;
        cost=task==Ant?.5:(task==Hopper||task==Walker)?.001:.1;
        survival=task==Cheetah?0.:task==Human?5.:1.;
        sigma=task==Human?.01:(task==Hopper||task==Walker)?.005:.1;
        last.resize(g,{1.,1.}); dirty.resize(g);
        for (int j=0;j<g;++j) {
            models.emplace_back(mj_copyModel(nullptr,base.get()),mj_deleteModel);
            scratch.emplace_back(mj_makeData(models[j].get()),mj_deleteData);
        }
        for (int i=0;i<n;++i) {
            data.emplace_back(mj_makeData(models[group[i]].get()),mj_deleteData);
            rng.emplace_back(seeds[i]);
        }
    }

    Array<float> reset(Array<double> factors, Array<double> states) {
        if (factors.size()!=g*2 || states.size()!=n*(base->nq+base->nv))
            throw invalid_argument("reset shape");
        params(factors.data());
        Array<float> out({n,obs});
        auto *o=out.mutable_data();
        auto *init=states.data();
        fill(returns.begin(),returns.end(),0.);
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int i=0;i<n;++i) {
            start(i,init+i*(base->nq+base->nv));
            observe(models[groups[i]].get(),data[i].get(),o+i*obs);
        }
        return out;
    }

    // 训练时写入最终观测和下一次决策的观测。评估时保留每个环境的第一个完整回合。
    int step(Array<float> actions, Array<double> factors, Array<float> output, bool evaluate) {
        int stride=evaluate?obs:2*obs+3;
        if (actions.size()!=n*act || output.size()!=n*stride || factors.size()!=g*2)
            throw invalid_argument("step shape");
        params(factors.data());
        int active=0, errors=0;
        auto *out=output.mutable_data();
        auto *a=actions.data();
        py::gil_scoped_release release;
        #pragma omp parallel for num_threads(threads) reduction(+:active,errors) schedule(dynamic,4)
        for (int i=0;i<n;++i) {
            if (evaluate && age[i]<0) continue;
            auto* m=models[groups[i]].get();
            auto* d=data[i].get();
            if (dirty[groups[i]]) mj_forward(m,d);
            double before=x(m,d), effort=0.;
            for (int j=0;j<act;++j) {
                double u=clamp(double(a[i*act+j]),-bound,bound);
                if (!isfinite(u)) { ++errors; }
                d->ctrl[j]=u;
                effort+=u*u;
            }
            for (int j=0;j<skip;++j) mj_step(m,d);
            mj_rnePostConstraint(m,d);
            double velocity=(x(m,d)-before)/(m->opt.timestep*skip);
            double r=(task==Human?1.25:1.)*velocity+survival-cost*effort;
            if (!isfinite(r) || d->warning[mjWARN_BADQPOS].number ||
                d->warning[mjWARN_BADQVEL].number || d->warning[mjWARN_BADQACC].number)
                ++errors;
            bool term=!healthy(m,d), limit=++age[i]>=1000;
            float* row=out+i*stride;
            observe(m,d,row);
            returns[i]+=r;
            if (evaluate) {
                if (term||limit) age[i]=-age[i];
                else ++active;
            } else {
                row[obs]=r; row[obs+1]=term; row[obs+2]=limit;
                if (term||limit) {
                    start(i,nullptr);
                    observe(m,d,row+obs+3);
                } else copy_n(row,obs,row+obs+3);
            }
        }
        if (errors) throw runtime_error("invalid MuJoCo state or control");
        return active;
    }
    py::tuple totals() const {return py::make_tuple(returns,age);}
};

PYBIND11_MODULE(_physics, m) {
    py::class_<Pool>(m,"Pool")
        .def(py::init<string,string,vector<int>,vector<uint64_t>,int>())
        .def("reset",&Pool::reset)
        .def("step",&Pool::step,py::arg("actions").noconvert(),py::arg("factors").noconvert(),
             py::arg("output").noconvert(),py::arg("evaluate"))
        .def("totals",&Pool::totals);
}
