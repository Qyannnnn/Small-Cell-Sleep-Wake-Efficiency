#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/nr-module.h"
#include "ns3/lte-ue-rrc.h"
#include "ns3/point-to-point-module.h"
#include "training_controller.h"
#include <cmath>
#include <fstream>
#include <random>
#include <sstream>
using namespace ns3;

// network-simulation: one training or test episode of the 5G network (1 MBS + 5 SBSs + UEs).
// The Python side (dfdrl) starts this program and chooses each SBS mode every 1 ms step.

int main(int argc,char** argv) {
 // ====================================================================================================
 // 1. Settings (defaults; overridden from the command line)
 // ====================================================================================================
 uint32_t openGymPort=0;
 std::string diagnosticsPrefix;
 bool diagnosticMcs0=false, mbsOffload=false, diagnosticUngatedSleep=false;
 uint32_t mbsCapacity=100, mbsPacketsPerStep=10;
 bool verifyGymSerialization=false;
 std::string sbsLoads;
 uint32_t numSbs=7,numUesPerSbs=2,steps=1000,seed=13; double load=1;
 // Random layout: each SBS gets U{uesMin..uesMax} UEs at U(ueDistMin, ueDistMax) m (0 = not used).
 uint32_t uesMin=0,uesMax=0; double ueDistMin=10,ueDistMax=70,ueTrafficRef=10;
 // Fixed UE count but random UE distance (not used in the final runs).
 bool ueDistRandom=false;
 // Random distances: keep each UE nearest to its own SBS.
 bool ueNearestHome=false;
 // Multiplier of every SBS's offered traffic.
 double trafficScale=1;
 // Indoor UEs (3GPP O2I): share of indoor UE links and share of those with the low-loss building model.
 double indoorShare=0,o2iLowLossShare=1;
 // Fixed UE layout CSV (sbs, distance_m, x_m, y_m; one row per UE). Used in the final runs.
 std::string uePositions;
 double attachSeconds=0.5; // time for all UEs to attach before the first decision step and traffic
 std::string scheduler="tdma-rr"; // NR MAC scheduler: tdma-rr, ofdma-rr, ofdma-pf
 // Antenna array rows = columns of every gNB and UE (ns-3 default 4).
 uint32_t antennaSide=4;
 // Radius (m) of the pentagon of five SBSs around the MBS.
 double sbsRing=100.0;
 // SBS carrier bandwidth (MHz) at 3.5 GHz. The MBS carrier is 20 MHz at 3.6 GHz.
 double sbsBandwidthMhz=20;
 // MBS transmit power (dBm).
 double mbsTxPowerDbm=23;
 auto& refs=fyp::NrTrainingController::References(); // normalisation references of the state and reward
 // RLC buffer of 1 MB, so the backlog an SBS releases on wake-up is not tail-dropped.
 Config::SetDefault("ns3::LteRlcUm::MaxTxBufferSize",UintegerValue(1024*1024));
 Config::SetDefault("ns3::LteRlcAm::MaxTxBufferSize",UintegerValue(1024*1024));
 // ====================================================================================================
 // 2. Command line and checks
 // ====================================================================================================
 CommandLine cmd; cmd.AddValue("verifyGymSerialization","Compare gym containers against pipe values without TCP",verifyGymSerialization); cmd.AddValue("diagnosticUngatedSleep","Diagnostic-only legacy user-plane sleep behavior",diagnosticUngatedSleep); cmd.AddValue("mbsOffload","Experimental dual-interface MBS NR fallback",mbsOffload); cmd.AddValue("mbsCapacity","MBS admitted outstanding packet limit",mbsCapacity); cmd.AddValue("mbsPacketsPerStep","MBS application send budget per 1 ms",mbsPacketsPerStep); cmd.AddValue("openGymPort","Optional ns3-gym port (0 uses stdio)",openGymPort); cmd.AddValue("numSbs","SBS count",numSbs); cmd.AddValue("uesPerSbs","UEs per SBS",numUesPerSbs); cmd.AddValue("steps","control steps",steps); cmd.AddValue("seed","seed",seed); cmd.AddValue("load","offered load",load); cmd.AddValue("sbsLoads","Optional comma-separated load factor per SBS (overrides load*(0.7+0.1 i))",sbsLoads); cmd.AddValue("diagnosticsPrefix","Optional CSV diagnostic prefix (empty disables)",diagnosticsPrefix); cmd.AddValue("diagnosticMcs0","Diagnostic-only MCS-0 control; requires diagnosticsPrefix",diagnosticMcs0); cmd.AddValue("uesMin","Random layout: minimum UEs per SBS (0 = fixed layout)",uesMin); cmd.AddValue("uesMax","Random layout: maximum UEs per SBS",uesMax); cmd.AddValue("ueDistMin","Random layout: minimum UE-SBS distance (m)",ueDistMin); cmd.AddValue("ueDistMax","Random layout: maximum UE-SBS distance (m)",ueDistMax); cmd.AddValue("ueDistRandom","Fixed UE count, random UE-SBS distance U(ueDistMin, ueDistMax) m",ueDistRandom); cmd.AddValue("ueNearestHome","Random distances: keep each UE nearer to its own SBS than to any other",ueNearestHome); cmd.AddValue("trafficScale","Multiplier of every SBS offered traffic",trafficScale); cmd.AddValue("ueTrafficRef","Random layout: UEs at which an SBS offers the reference load",ueTrafficRef); cmd.AddValue("indoorShare","Share of O2I (indoor) UE links, 3GPP building penetration loss (0 = all outdoor)",indoorShare); cmd.AddValue("o2iLowLossShare","Share of indoor links with the low-loss building model",o2iLowLossShare); cmd.AddValue("attachSeconds","Attach time before the first step and traffic (s)",attachSeconds); cmd.AddValue("scheduler","NR MAC scheduler: tdma-rr, ofdma-rr or ofdma-pf",scheduler); cmd.AddValue("antennaSide","Antenna array rows = columns of every gNB and UE (ns-3 default 4)",antennaSide); cmd.AddValue("sbsRing","Five-SBS layout: pentagon radius around the MBS (m)",sbsRing); cmd.AddValue("sbsBandwidthMhz","SBS carrier bandwidth (MHz)",sbsBandwidthMhz); cmd.AddValue("mbsTxPowerDbm","MBS transmit power (dBm)",mbsTxPowerDbm); cmd.AddValue("trafficRef","CP2 traffic reference lambda_max (packets per step)",refs.traffic); cmd.AddValue("rRefMbps","CP2 throughput reference R_ref (Mbps); also the full-load point of the SBS power model",refs.throughputMbps); cmd.AddValue("sinrMinDb","CP2 SINR normalisation lower bound (dB)",refs.sinrMinDb); cmd.AddValue("sinrMaxDb","CP2 SINR normalisation upper bound (dB)",refs.sinrMaxDb); cmd.AddValue("qMax","CP2 SBS buffer limit Q_i^max (packets)",refs.qMax); cmd.AddValue("packetSizeBytes","CP2 B_pkt, application packet size in bytes (default 1200; final runs 1500 as [29])",refs.packetBytes);cmd.AddValue("uePositions","Fixed layout CSV (sbs, distance_m, x_m, y_m per UE); empty = generated layout",uePositions); cmd.Parse(argc,argv);
 NS_ABORT_MSG_IF(indoorShare<0||indoorShare>1||o2iLowLossShare<0||o2iLowLossShare>1,"indoorShare and o2iLowLossShare must be in [0, 1]");
 // The MBS also attaches every UE (offloading), so with > 40 UEs in total it exceeds the 40 SRS slots of the default
 // 40 ms SRS periodicity and RRC setup aborts ("could not find RNTI = 0"). 80 ms gives 80 slots per cell.
 if(uesMin>0||!uePositions.empty()) Config::SetDefault("ns3::LteEnbRrc::SrsPeriodicity",UintegerValue(80));
 NS_ABORT_MSG_IF(antennaSide==0||antennaSide>8,"antennaSide must be 1..8");
 if(antennaSide!=4) { Config::SetDefault("ns3::UniformPlanarArray::NumRows",UintegerValue(antennaSide)); Config::SetDefault("ns3::UniformPlanarArray::NumColumns",UintegerValue(antennaSide)); }
 if(indoorShare>0) {
     Config::SetDefault("ns3::ThreeGppChannelConditionModel::O2iThreshold",DoubleValue(indoorShare));
     Config::SetDefault("ns3::ThreeGppChannelConditionModel::O2iLowLossThreshold",DoubleValue(o2iLowLossShare));
 }
 NS_ABORT_MSG_IF(numSbs==0||numSbs>7||numUesPerSbs==0||steps==0||load<=0,"invalid configuration");
 NS_ABORT_MSG_IF(diagnosticUngatedSleep&&diagnosticsPrefix.empty(),"Ungated sleep control requires diagnosticsPrefix");
 NS_ABORT_MSG_IF(mbsOffload && (!mbsCapacity||!mbsPacketsPerStep),"MBS capacity and budget must be positive");
 NS_ABORT_MSG_IF(diagnosticMcs0&&diagnosticsPrefix.empty(),"MCS-0 control requires diagnosticsPrefix");
 RngSeedManager::SetSeed(seed); RngSeedManager::SetRun(1);
 const bool fixedUes=!uePositions.empty(), randomUes=uesMin>0, randomDist=randomUes||ueDistRandom;
 NS_ABORT_MSG_IF(fixedUes&&(randomUes||ueDistRandom),"uePositions cannot be combined with a random layout");
 NS_ABORT_MSG_IF((randomUes||fixedUes)&&ueTrafficRef<=0,"ueTrafficRef must be positive");
 NS_ABORT_MSG_IF(randomUes&&(uesMax<uesMin||ueDistMin<1||ueDistMax<ueDistMin),"invalid random-UE configuration");
 // ====================================================================================================
 // 3. UE layout (read the UE positions file)
 // ====================================================================================================
 std::mt19937 layoutRng(seed*2654435761u+12345u); // layout depends only on the simulator seed
 std::vector<uint32_t> ueCounts(numSbs,numUesPerSbs);
 if(randomUes) for(auto& c:ueCounts) c=std::uniform_int_distribution<uint32_t>(uesMin,uesMax)(layoutRng);

 // Fixed layout: one row per UE (columns sbs, distance_m, x_m, y_m), grouped by SBS (SBS1 first).
 // Every episode uses exactly these positions; the UE count of each SBS is counted from the file.
 struct FixedUe
 {
     uint32_t sbs;   // 1-based SBS number
     double dist;    // distance to its SBS (m), used as a check
     double x;       // position (m)
     double y;
 };
 std::vector<FixedUe> fixedLayout;

 auto splitCsv = [](const std::string& line)
 {
     std::vector<std::string> fields;
     std::stringstream ss(line);
     std::string field;
     while (std::getline(ss, field, ','))
     {
         fields.push_back(field);
     }
     return fields;
 };

 if (fixedUes)
 {
     std::ifstream in(uePositions);
     NS_ABORT_MSG_IF(!in, "cannot open uePositions " << uePositions);

     // Header: find the columns we need by name.
     std::string line;
     std::getline(in, line);
     const std::vector<std::string> head = splitCsv(line);
     auto column = [&](const std::string& name)
     {
         for (size_t k = 0; k < head.size(); k++)
         {
             if (head[k] == name) return k;
         }
         NS_ABORT_MSG("uePositions has no column " << name);
         return size_t(0);
     };
     const size_t colSbs = column("sbs");
     const size_t colDist = column("distance_m");
     const size_t colX = column("x_m");
     const size_t colY = column("y_m");

     // Rows: one UE each; count the UEs of every SBS.
     std::fill(ueCounts.begin(), ueCounts.end(), 0);
     while (std::getline(in, line))
     {
         if (line.empty()) continue;
         const std::vector<std::string> v = splitCsv(line);
         FixedUe u{uint32_t(std::stoul(v.at(colSbs))), std::stod(v.at(colDist)), std::stod(v.at(colX)), std::stod(v.at(colY))};

         NS_ABORT_MSG_IF(u.sbs < 1 || u.sbs > numSbs, "uePositions: SBS " << u.sbs << " outside 1.." << numSbs);
         NS_ABORT_MSG_IF(!fixedLayout.empty() && u.sbs < fixedLayout.back().sbs, "uePositions rows must be grouped by SBS");
         fixedLayout.push_back(u);
         ++ueCounts[u.sbs - 1];
     }

     // Every SBS needs at least one UE.
     for (uint32_t i = 0; i < numSbs; i++)
     {
         NS_ABORT_MSG_IF(ueCounts[i] == 0, "uePositions: SBS " << i + 1 << " has no UE");
     }
 }

 std::vector<uint32_t> ueHome; // UEs grouped by SBS: ueHome[ue] = its SBS
 for(uint32_t i=0;i<numSbs;i++) for(uint32_t k=0;k<ueCounts[i];k++) ueHome.push_back(i);
 const uint32_t numMbs=1,numUes=ueHome.size();
    // ====================================================================================================
    // 4. Create the base station nodes
    // ====================================================================================================
    NodeContainer mbsNodes;
    mbsNodes.Create(numMbs);

    NodeContainer sbsNodes;
    sbsNodes.Create(numSbs);

    NodeContainer allGnbNodes;
    allGnbNodes.Add(mbsNodes);
    allGnbNodes.Add(sbsNodes);

    std::cout << "Created " << mbsNodes.GetN()
              << " MBS and " << sbsNodes.GetN()
              << " SBS nodes." << std::endl;

    // ====================================================================================================
    // 5. Position the base stations
    // ====================================================================================================

    MobilityHelper mobility;
    mobility.SetMobilityModel(
        "ns3::ConstantPositionMobilityModel");

    mobility.Install(allGnbNodes);

    // MBS at the centre, height 25 m.
    mbsNodes.Get(0)->GetObject<MobilityModel>()->SetPosition(
        Vector(0.0, 0.0, 25.0));

    // Seven SBSs, height 10 m.
    const Vector sbsPositions[7] = {
        Vector(100.0,    0.0, 10.0),
        Vector(50.0,    86.6, 10.0),
        Vector(-50.0,   86.6, 10.0),
        Vector(-100.0,   0.0, 10.0),
        Vector(-50.0,  -86.6, 10.0),
        Vector(50.0,   -86.6, 10.0),
        Vector(0.0,      0.0, 10.0)
    };

    for (uint32_t i = 0; i < numSbs; ++i)
    {
        Vector p = sbsPositions[i];
        if (numSbs == 5) // regular pentagon, sbsRing m from the MBS (side = 1.176 sbsRing)
        {
            const double a = 3.14159265358979323846 * (0.5 + 2.0 * i / 5.0);
            p = Vector(sbsRing * std::cos(a), sbsRing * std::sin(a), 10.0);
        }
        sbsNodes.Get(i)->GetObject<MobilityModel>()->SetPosition(p);
    }

    std::cout << "Base station positions configured."
              << std::endl;

    // ====================================================================================================
    // 6. Create and position the UEs
    // ====================================================================================================

    NodeContainer ueNodes;
    ueNodes.Create(numUes);

    mobility.Install(ueNodes);

    const double pi = 3.14159265358979323846;

    // For each SBS area:
    //   10 UEs at radius 15 m
    //   10 UEs at radius 30 m
    for (uint32_t sbs = 0, ueIndex = 0; sbs < numSbs; ++sbs)
    {
        Vector sbsPosition =
            sbsNodes.Get(sbs)
                ->GetObject<MobilityModel>()
                ->GetPosition();

        for (uint32_t ue = 0; ue < ueCounts[sbs]; ++ue, ++ueIndex)
        {
            const uint32_t positionOnRing = ue % 10;
            double radius = 0, x = 0, y = 0;
            if (fixedUes) // the position from the CSV; the file's distance must match the simulator's SBS position
            {
                const FixedUe& u = fixedLayout[ueIndex];
                x = u.x; y = u.y; radius = std::hypot(x - sbsPosition.x, y - sbsPosition.y);
                NS_ABORT_MSG_IF(std::abs(radius - u.dist) > 0.5, "uePositions UE " << ueIndex + 1 << ": " << radius
                                << " m from its SBS, file says " << u.dist << " m (SBS layout differs?)");
            }
            for (uint32_t attempt = 0; !fixedUes; ++attempt)
            {
                NS_ABORT_MSG_IF(attempt == 10000, "no UE position nearer to its own SBS");
                // Fixed layout: rings at 15 m / 30 m. Random layout: U(ueDistMin, ueDistMax) m, uniform angle.
                radius = randomDist
                    ? std::uniform_real_distribution<double>(ueDistMin, ueDistMax)(layoutRng)
                    : ((ue < 10) ? 15.0 : 30.0);
                const double angle = randomDist
                    ? std::uniform_real_distribution<double>(0.0, 2.0 * pi)(layoutRng)
                    : 2.0 * pi * positionOnRing / 10.0;
                x = sbsPosition.x + radius * std::cos(angle);
                y = sbsPosition.y + radius * std::sin(angle);
                bool nearest = true;
                for (uint32_t other = 0; other < numSbs && ueNearestHome && randomDist; ++other)
                {
                    const Vector o = sbsNodes.Get(other)->GetObject<MobilityModel>()->GetPosition();
                    if (other != sbs && std::hypot(x - o.x, y - o.y) < radius) nearest = false;
                }
                if (nearest) break;
            }

            ueNodes.Get(ueIndex)
                ->GetObject<MobilityModel>()
                ->SetPosition(Vector(x, y, 1.5));
            std::cerr << "UE_POS ue=" << ueIndex << " sbs=" << sbs << " dist_m=" << radius << '\n';
        }
    }

    std::cout << "Created and positioned "
              << ueNodes.GetN()
              << " UEs." << std::endl;

    // ====================================================================================================
    // 7. Create 5G-LENA helpers
    // ====================================================================================================

    Ptr<NrPointToPointEpcHelper> epcHelper =
        CreateObject<NrPointToPointEpcHelper>();

    Ptr<IdealBeamformingHelper> beamformingHelper =
        CreateObject<IdealBeamformingHelper>();

    Ptr<NrHelper> nrHelper =
        CreateObject<NrHelper>();

    nrHelper->SetBeamformingHelper(beamformingHelper);
    nrHelper->SetEpcHelper(epcHelper);
    // MAC scheduler: TDMA RR = one UE per slot; OFDMA RR = several UEs share a slot. The sleep gate applies to both.
    const TypeId schedulerType=TypeId::LookupByName(scheduler=="ofdma-rr"?"ns3::NrMacSchedulerOfdmaRR":
                                                    scheduler=="ofdma-pf"?"ns3::NrMacSchedulerOfdmaPF":"ns3::NrMacSchedulerTdmaRR");
    NS_ABORT_MSG_IF(scheduler!="tdma-rr"&&scheduler!="ofdma-rr"&&scheduler!="ofdma-pf","scheduler must be tdma-rr, ofdma-rr or ofdma-pf");
    nrHelper->SetSchedulerTypeId(schedulerType);
    nrHelper->SetSchedulerAttribute("StartingMcsDl", UintegerValue(1));
    if(diagnosticMcs0)nrHelper->SetSchedulerAttribute("StartingMcsDl", UintegerValue(0));

    std::cout << "5G-LENA helpers initialized."
              << std::endl;

    // ====================================================================================================
    // 8. Configure NR operating band
    // ====================================================================================================

    // Reuse settings from the verified connectivity test.
    // Frequency, bandwidth and UMi scenario are selected values,
    // not untouched 5G-LENA defaults.
    const double centralFrequency = 3.5e9;
    const double bandwidth = sbsBandwidthMhz * 1e6;
    const uint8_t numCcPerBand = 1;

    CcBwpCreator ccBwpCreator;

    CcBwpCreator::SimpleOperationBandConf bandConf(
        centralFrequency,
        bandwidth,
        numCcPerBand,
        BandwidthPartInfo::UMi_StreetCanyon);

    OperationBandInfo band =
        ccBwpCreator.CreateOperationBandContiguousCc(bandConf);

    nrHelper->InitializeOperationBand(&band);
    CcBwpCreator::SimpleOperationBandConf mbsConf(3.6e9, 20e6, numCcPerBand, BandwidthPartInfo::UMi_StreetCanyon);
    OperationBandInfo mbsBand = ccBwpCreator.CreateOperationBandContiguousCc(mbsConf);
    if(mbsOffload) nrHelper->InitializeOperationBand(&mbsBand);
    auto mbsBwps = CcBwpCreator::GetAllBwps({mbsBand});

    BandwidthPartInfoPtrVector allBwps =
        CcBwpCreator::GetAllBwps({band});

    std::cout << "NR operating band configured: "
              << "3.5 GHz, " << sbsBandwidthMhz << " MHz." << std::endl;

    // ====================================================================================================
    // 9. Install NR devices
    // ====================================================================================================

    // gNB index 0 is the MBS.
    // gNB indices 1-7 are the SBSs.
    NetDeviceContainer gnbNetDev;
    if(mbsOffload) {
        gnbNetDev.Add(nrHelper->InstallGnbDevice(mbsNodes, mbsBwps));
        gnbNetDev.Add(nrHelper->InstallGnbDevice(sbsNodes, allBwps));
    } else gnbNetDev = nrHelper->InstallGnbDevice(allGnbNodes, allBwps);

    std::ofstream schedulerSettings;
    if(!diagnosticsPrefix.empty()) {
        schedulerSettings.open(diagnosticsPrefix+"-scheduler.csv");
        if(!schedulerSettings)throw std::runtime_error("Cannot open scheduler settings CSV");
        schedulerSettings<<"gnb_index,sbs,scheduler_type,starting_mcs_dl,fixed_mcs_dl,one_symbol_tb_bytes\n";
    }
    for(uint32_t i=0;i<gnbNetDev.GetN();i++) {
        auto scheduler=DynamicCast<NrMacSchedulerNs3>(nrHelper->GetScheduler(gnbNetDev.Get(i),0));
        NS_ABORT_MSG_IF(!scheduler||scheduler->GetStartMcsDl()!=(diagnosticMcs0?0:1)||scheduler->IsDlMcsFixed(),"Startup MCS or adaptive MCS verification failed");
        NS_ABORT_MSG_IF(scheduler->GetInstanceTypeId()!=schedulerType,"Unexpected scheduler algorithm");
        if(schedulerSettings)schedulerSettings<<i<<','<<int(i)-1<<','<<scheduler->GetInstanceTypeId().GetName()<<','<<unsigned(scheduler->GetStartMcsDl())<<','<<scheduler->IsDlMcsFixed()<<','<<scheduler->GetDlAmc()->CalculateTbSize(scheduler->GetStartMcsDl(),53)<<'\n';
    }
    NetDeviceContainer ueNetDev =
        nrHelper->InstallUeDevice(ueNodes, allBwps);

    NetDeviceContainer mbsUeNetDev;
    if(mbsOffload) mbsUeNetDev = nrHelper->InstallUeDevice(ueNodes, mbsBwps);

    for (uint32_t i = 0; i < gnbNetDev.GetN(); ++i)
    {
        nrHelper->GetGnbPhy(gnbNetDev.Get(i), 0)
            ->SetAttribute(
                "Numerology",
                UintegerValue(1));

        // SBS 23 dBm; the MBS (gNB index 0 with mbsOffload) uses mbsTxPowerDbm.
        nrHelper->GetGnbPhy(gnbNetDev.Get(i), 0)
            ->SetAttribute(
                "TxPower",
                DoubleValue(mbsOffload && i == 0 ? mbsTxPowerDbm : 23.0));

        DynamicCast<NrGnbNetDevice>(
            gnbNetDev.Get(i))->UpdateConfig();
    }

    for (uint32_t i = 0; i < ueNetDev.GetN(); ++i)
    {
        DynamicCast<NrUeNetDevice>(
            ueNetDev.Get(i))->UpdateConfig();
    }

    for(uint32_t i=0;i<mbsUeNetDev.GetN();i++) DynamicCast<NrUeNetDevice>(mbsUeNetDev.Get(i))->UpdateConfig();

    std::cout << "Installed " << gnbNetDev.GetN()
              << " NR gNB devices and "
              << ueNetDev.GetN()
              << " NR UE devices." << std::endl;

    // ====================================================================================================
    // 10. Connect remote host to 5G core
    // ====================================================================================================

    Ptr<Node> pgw = epcHelper->GetPgwNode();

    NodeContainer remoteHostContainer;
    remoteHostContainer.Create(1);

    Ptr<Node> remoteHost =
        remoteHostContainer.Get(0);

    InternetStackHelper internet;
    internet.Install(remoteHostContainer);

    PointToPointHelper p2ph;

    p2ph.SetDeviceAttribute(
        "DataRate",
        DataRateValue(DataRate("100Gb/s")));

    p2ph.SetChannelAttribute(
        "Delay",
        TimeValue(MilliSeconds(1)));

    NetDeviceContainer internetDevices =
        p2ph.Install(pgw, remoteHost);

    // Diagnostic: capture packets on the remote-host to PGW link.


    Ipv4AddressHelper ipv4h;
    ipv4h.SetBase("1.0.0.0", "255.0.0.0");

    Ipv4InterfaceContainer internetIpIfaces =
        ipv4h.Assign(internetDevices);

    std::cout << "Remote host connected to 5G core."
              << std::endl;

    // ====================================================================================================
    // 11. Configure remote host routing
    // ====================================================================================================

    Ipv4StaticRoutingHelper ipv4RoutingHelper;

    Ptr<Ipv4StaticRouting> remoteHostStaticRouting =
        ipv4RoutingHelper.GetStaticRouting(
            remoteHost->GetObject<Ipv4>());

    remoteHostStaticRouting->AddNetworkRouteTo(
        Ipv4Address("7.0.0.0"),
        Ipv4Mask("255.0.0.0"),
        1);

    std::cout << "Remote host routing configured."
              << std::endl;

    // ====================================================================================================
    // 12. Assign IP addresses to all UEs
    // ====================================================================================================

    internet.Install(ueNodes);

    Ipv4InterfaceContainer ueIpIface =
        epcHelper->AssignUeIpv4Address(ueNetDev);

    Ipv4InterfaceContainer mbsUeIps;
    if(mbsOffload) mbsUeIps = epcHelper->AssignUeIpv4Address(mbsUeNetDev);

    for (uint32_t i = 0; i < ueNodes.GetN(); ++i)
    {
        Ptr<Ipv4StaticRouting> ueStaticRouting =
            ipv4RoutingHelper.GetStaticRouting(
                ueNodes.Get(i)->GetObject<Ipv4>());

        ueStaticRouting->SetDefaultRoute(
            epcHelper->GetUeDefaultGatewayAddress(),
            1);
    }

    std::cout << "Assigned IP addresses to "
              << ueIpIface.GetN()
              << " UEs." << std::endl;

    std::cout << "First UE IP: "
            << ueIpIface.GetAddress(0) << std::endl;

    std::cout << "Last UE IP: "
            << ueIpIface.GetAddress(numUes - 1) << std::endl;

    // ====================================================================================================
    // 13. Print the cell ID of every base station
    // ====================================================================================================

    std::cout << "\n=== NR gNB CELL MAPPING ===\n";

    for (uint32_t i = 0; i < gnbNetDev.GetN(); ++i)
    {
        Ptr<NrGnbNetDevice> gnb =
            DynamicCast<NrGnbNetDevice>(gnbNetDev.Get(i));

        std::cout << (i == 0 ? "MBS" : "SBS")
                << " index=" << i
                << " cellId=" << gnb->GetCellId()
                << std::endl;
    }

    // ====================================================================================================
    // 14. Attach each UE to its own SBS (and to the MBS for offloading)
    // ====================================================================================================
    for (uint32_t i=0;i<numUes;i++) nrHelper->AttachToEnb(ueNetDev.Get(i),gnbNetDev.Get(ueHome[i]+1));
    if(mbsOffload) for(uint32_t i=0;i<numUes;i++) nrHelper->AttachToEnb(mbsUeNetDev.Get(i),gnbNetDev.Get(0));
    // ====================================================================================================
    // 15. Create the training controller and set each SBS load
    // ====================================================================================================
    fyp::NrTrainingController controller(numSbs,ueCounts,steps,load);
    {
        std::vector<double> loads;
        if(!sbsLoads.empty()) { std::stringstream ss(sbsLoads); std::string item; while(std::getline(ss,item,',')) loads.push_back(std::stod(item)); }
        if(randomUes||fixedUes) { // more UEs, more traffic: scale each SBS's load by its UE count
            if(loads.empty()) loads.assign(numSbs,load);
            NS_ABORT_MSG_IF(loads.size()!=numSbs,"sbsLoads needs one value per SBS");
            for(uint32_t i=0;i<numSbs;i++) loads[i]*=double(ueCounts[i])/ueTrafficRef;
        }
        if(trafficScale!=1) {
            if(loads.empty()) for(uint32_t i=0;i<numSbs;i++) loads.push_back(load*(.7+.1*i));
            for(auto& l:loads) l*=trafficScale;
        }
        if(!loads.empty()) controller.SetSbsLoads(loads);
        std::cout << "UE layout:"; for(uint32_t i=0;i<numSbs;i++) std::cout << " sbs" << i << "=" << ueCounts[i] << "UEs/load" << (loads.empty()?load*(.7+.1*i):loads[i]); std::cout << std::endl;
    }
    // ====================================================================================================
    // 16. Connect the Python agents and the SINR traces
    // ====================================================================================================
    if(openGymPort)controller.ConfigureGym(openGymPort);
    if(!diagnosticsPrefix.empty())controller.ConfigureDiagnostics(diagnosticsPrefix);
    controller.SetVerifyGymSerialization(verifyGymSerialization);
    controller.SetDiagnosticUngatedSleep(diagnosticUngatedSleep);
    controller.ConfigureService(mbsOffload,mbsCapacity,mbsPacketsPerStep);
    controller.Setup(remoteHost,ueNodes,ueIpIface,gnbNetDev,mbsUeIps);
    if(mbsOffload) for(uint32_t i=0;i<numUes;i++) {
        auto uePhy=nrHelper->GetUePhy(mbsUeNetDev.Get(i),0);
        uePhy->TraceConnectWithoutContext("DlDataSinr",MakeBoundCallback(+[](fyp::NrTrainingController* c,uint32_t u,uint16_t cell,uint16_t rnti,double sinr,uint16_t bwp,uint8_t stream){c->MbsSinr(u,cell,rnti,sinr,bwp,stream);},&controller,i));
        if(controller.HasDiagnostics()) for(uint8_t stream=0;stream<uePhy->GetNumberOfStreams();stream++) uePhy->GetSpectrumPhy(stream)->TraceConnectWithoutContext("RxPacketTraceUe",MakeBoundCallback(+[](fyp::NrTrainingController* c,uint32_t u,RxPacketTraceParams p){c->Tb(u,p);},&controller,i));
    }
    if(mbsOffload) nrHelper->GetGnbPhy(gnbNetDev.Get(0),0)->GetSpectrumPhy(0)->TraceConnectWithoutContext("TxPacketBurstTrace",MakeBoundCallback(+[](fyp::NrTrainingController* c,Ptr<const PacketBurst> burst,Time duration){c->MbsRadio(burst,duration);},&controller));
    for(uint32_t i=0;i<numUes;i++) nrHelper->GetUePhy(ueNetDev.Get(i),0)->TraceConnectWithoutContext("DlDataSinr",MakeBoundCallback(+[](fyp::NrTrainingController* c,uint32_t u,uint16_t cell,uint16_t rnti,double sinr,uint16_t bwp,uint8_t stream){ c->Sinr(u,cell,rnti,sinr,bwp,stream); },&controller,i));
    if(controller.HasDiagnostics())for(uint32_t i=0;i<numUes;i++) {
        auto uePhy=nrHelper->GetUePhy(ueNetDev.Get(i),0);
        for(uint8_t stream=0;stream<uePhy->GetNumberOfStreams();stream++) {
            bool connected=uePhy->GetSpectrumPhy(stream)->TraceConnectWithoutContext("RxPacketTraceUe",MakeBoundCallback(+[](fyp::NrTrainingController* c,uint32_t u,RxPacketTraceParams p){c->Tb(u,p);},&controller,i));
            NS_ABORT_MSG_IF(!connected,"Cannot connect NR TB diagnostic trace");
        }
    }
    if(controller.HasDiagnostics())for(uint32_t i=0;i<numSbs;i++) {
        bool connected=nrHelper->GetScheduler(gnbNetDev.Get(i+1),0)->TraceConnectWithoutContext("DlTbGrant",MakeBoundCallback(+[](fyp::NrTrainingController* c,uint32_t s,uint16_t r,uint8_t stream,uint8_t mcs,uint32_t rbg,uint32_t bytes,bool rejected){c->Grant(s,r,stream,mcs,rbg,bytes,rejected);},&controller,i));
        // The grant trace is optional; the other diagnostics still run.
        if(!connected) std::cerr<<"DIAG_NOTE sbs="<<i<<" candidate TB grant trace not available, grants.csv stays empty\n";
    }
    if(controller.HasDiagnostics())for(uint32_t i=0;i<numSbs;i++) {
        auto spectrum=nrHelper->GetGnbPhy(gnbNetDev.Get(i+1),0)->GetSpectrumPhy(0);
        bool data=spectrum->TraceConnectWithoutContext("TxPacketBurstTrace",MakeBoundCallback(+[](fyp::NrTrainingController* c,uint32_t s,Ptr<const PacketBurst> burst,Time duration){c->Radio(s,burst,duration);},&controller,i));
        bool ctrl=spectrum->TraceConnectWithoutContext("TxCtrlTrace",MakeBoundCallback(+[](fyp::NrTrainingController* c,uint32_t s,Time duration){c->Control(s,duration);},&controller,i));
        NS_ABORT_MSG_IF(!data||!ctrl,"Cannot connect PHY transmission diagnostics");
    }
    std::cout << "UE attachment initiated."
              << std::endl;

    // ====================================================================================================
    // 17. Run the episode
    // ====================================================================================================
    Simulator::Schedule(Seconds(attachSeconds),&fyp::NrTrainingController::Start,&controller);
    Simulator::Stop(Seconds(attachSeconds+steps*.001+.001));
    Simulator::Run();
    if(controller.HasDiagnostics()) {
        std::ofstream mapping(diagnosticsPrefix+"-ue-mapping.csv");
        if(!mapping)throw std::runtime_error("Cannot open UE diagnostic mapping");
        mapping<<"ue,sbs,ip,expected_cell_id,actual_cell_id,rrc_cell_id,rnti,rrc_state,mbs_ip,mbs_rrc_cell_id\n";
        for(uint32_t i=0;i<numUes;i++) {
            auto ue=DynamicCast<NrUeNetDevice>(ueNetDev.Get(i));
            auto rrc=ue->GetRrc();
            mapping<<i<<','<<ueHome[i]<<','<<ueIpIface.GetAddress(i)<<','<<DynamicCast<NrGnbNetDevice>(gnbNetDev.Get(ueHome[i]+1))->GetCellId()<<','<<ue->GetCellId()<<','<<rrc->GetCellId()<<','<<rrc->GetRnti()<<','<<rrc->GetState();
            if(mbsOffload)mapping<<','<<mbsUeIps.GetAddress(i)<<','<<DynamicCast<NrUeNetDevice>(mbsUeNetDev.Get(i))->GetRrc()->GetCellId();
            else mapping<<",,";
            mapping<<'\n';
        }
    }
    Simulator::Destroy(); return 0;
}
